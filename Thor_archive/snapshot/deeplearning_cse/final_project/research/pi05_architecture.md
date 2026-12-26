# π0.5 profiling implementation and evidence

This experiment profiles Physical Intelligence's **official `pi05_base` weights**, using the official OpenPI PyTorch flow-matching implementation and DROID embodiment preprocessing. It is not the separately fine-tuned `pi05_droid` checkpoint. Inputs are seeded synthetic RGB images, a fixed eight-dimensional robot state and a real tokenized instruction. Latency does not establish robot task success.

## Exact implementation

- Repository: [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi), commit `215abfb217dbac7d5f1273282331b9b1866c0479`.
- Weights: `gs://openpi-assets/checkpoints/pi05_base`, 12,441,749,581 stored bytes. Every downloaded object is pinned to its GCS generation and verified against its CRC32C. See `checkpoints/pi05_base/gcs_manifest.json`. Source checkpoint tensors are float32: **3,353,433,872 parameters**.
- The two official tensor-layout conversion functions are executed unmodified from [convert_jax_model_to_pytorch.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/convert_jax_model_to_pytorch.py). Conversion occurs in CPU memory; no duplicate checkpoint is stored.
- Inference uses OpenPI's mixed precision: 3,233,713,264 BF16 elements and 119,720,608 FP32 elements. Patch embeddings, selected normalization parameters and outer action/time projections retain FP32. This is not quantization to INT8/FP8.
- Native `pytorch_compile_mode` defaults to `max-autotune`; profiling explicitly sets it to `None`. Results therefore describe **eager PyTorch**, not the repository's compiled default or optimized deployment.
- Gemma prefix attention, Gemma expert attention and the observed default SigLIP attention are all **eager** in this configuration. No FlashAttention or TensorRT substitution is made.

## Input and output workload

Batch size is 1. DROID preprocessing supplies two valid camera images and a third masked zero image. Each slot is `[1,3,224,224]`; OpenPI still runs the full vision encoder for the masked image. Three slots therefore produce 768 visual tokens. The instruction is `Pick up the red block and place it in the bowl.` Robot state is `[0,0,0,-1.5,0,1.5,0,0.5]`, normalized with the official base checkpoint's DROID quantiles.

State is discretized into the language prompt, not appended as a continuous expert token. The prompt has 52 valid tokens and is padded to 200. Prefix sequence length is therefore **968**, including masked image and text positions. Action tensors are `[1,50,32]`; DROID output transforms unnormalize the first eight coordinates and return `[1,50,8]`.

Changing `num_cameras` to 1 or 3 changes the attention mask and synthetic view contents, but the current official implementation still computes three vision slots. Such a change is a **mask/input ablation**, not a camera-compute scaling experiment. The canonical benchmark retains two actual DROID cameras.

## Detailed execution hierarchy

1. CPU preprocessing: DROID input repacking → quantile state normalization → resize/pad → SentencePiece prompt and discrete state tokenization → state padding to 32 → batching.
2. Host-to-device copies and image conversion: uint8 to float32, NHWC to NCHW, scaling to `[-1,1]`.
3. Native `sample_actions`:
   - Gaussian action noise `[1,50,32]`.
   - Observation image preparation, including official channel-format handling.
   - Prefix embedding:
     - **Three sequential vision calls**, including the masked slot.
     - Per image: 14×14 convolutional patch embedding → 256 positions of width 1152 → **27 SigLIP encoder blocks** → final LayerNorm → linear multimodal projector, 1152→2048.
     - Per SigLIP block: LayerNorm → q/k/v projections → attention score matrix → FP32 softmax → value aggregation → output projection → residual → LayerNorm → MLP 1152→4304→1152 with activation → residual. Sixteen heads have head dimension 72.
     - Token embedding of 200 prompt positions, width 2048, with embedding scale; concatenation and prefix mask construction.
   - **One VLM prefill**, producing the reusable KV cache: **18 Gemma decoder layers**, width 2048, eight query heads, one KV head, head dimension 256, MLP width 16384.
     - Per layer: RMSNorm → q/k/v projection → RoPE → KV cache update → grouped-query attention/repeated KV → eager score/softmax/value operations → output projection and residual → RMSNorm → gated MLP (gate/up/down projections and activation) → residual.
     - The prefix cache is reused for every flow step; vision and VLM prefill are not rerun per step.
   - **Ten flow-matching Euler steps** by default:
     - Noisy-action projection 32→1024.
     - Sinusoidal timestep embedding, including native float64 intermediate arithmetic, then two 1024→1024 timestep MLP layers.
     - Suffix mask and position construction. There are 50 action query positions and 1018 combined prefix-plus-suffix key positions.
     - **18 Gemma action-expert decoder layers**, hidden width 1024, eight query heads, one KV head, head dimension 256, gated MLP width 4096.
     - Each expert layer uses timestep-conditioned adaptive RMS normalization before attention and before the MLP. Each normalization projects a width-1024 condition into 3072 scale/shift/gate values; final adaptive normalization adds one more such projection.
     - Final expert normalization → FP32 cast → action output projection 1024→32.
     - Euler update `x_t = x_t + dt * v_t`; timestep update and loop condition.
4. Device-to-host action/state copies.
5. CPU quantile action unnormalization and slicing to eight DROID coordinates.

The native Python `while` condition depends on a GPU scalar, so it can synchronize the host and device once per loop test. This behavior is retained, as are eager attention and CPU preprocessing. A theoretical FLOP ratio alone cannot explain the measured latency.

## Parameter accounting

| Forward component | Parameters |
|---|---:|
| SigLIP vision tower | 412,442,352 |
| Multimodal projector | 2,361,344 |
| Gemma language prefix | 2,508,531,712 |
| Gemma action expert, including adaptive norms | 427,932,672 |
| Outer action and timestep projections | 2,165,792 |
| **Total loaded forward path** | **3,353,433,872** |

The `gemma_300m` variant name describes the base expert configuration; the π0.5 adaptive normalization projections increase the actual expert count to approximately 428M. The upstream PyTorch model constructor also creates token-output heads that are never called during flow inference. The expert token head is not supplied by the official Orbax checkpoint. The adapter removes both unused token-output heads, then requires a strict state-dict load for every remaining parameter. It does not retain or benchmark randomly initialized forward weights. Removing these unused modules changes parameter/storage inventory, not the executed policy math.

Meta-device construction avoids allocating initialized weights before loading. Nonpersistent vision position IDs and rotary frequency buffers are recreated on CPU through the official constructors; every parameter and buffer is checked for successful materialization. CPU validation completed with `torch.cuda.is_initialized() == False`; see `pi05_cpu_load_validation.json`.

## Measurement interpretation

End-to-end timing includes preprocessing, transfers, generation and output transforms. Checkpoint download, loading, model conversion, warmup, robot camera acquisition, communication/RPC, simulation and actuator execution are excluded. A 50-action chunk's inference latency is not the single-action control period, and dividing latency by 50 is only amortized compute cost.

Nested CUDA-event spans include host launch gaps and instrumentation overhead. Parent/child times are inclusive; only exclusive values should be summed across the full tree. Repeated calls are aggregated in the hierarchy but preserved individually in the denoising-step view. The separate `torch.profiler` trace measures operators and kernels under its own instrumentation and should not replace the uninstrumented baseline.

The model paper and released implementation are distinct scopes. The [π0.5 paper](https://arxiv.org/abs/2504.16054) describes heterogeneous co-training and open-world robotic generalization. The [official OpenPI README](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md) states that its π0.5 implementation supports the flow-matching head. This benchmark does not time a separate high-level semantic planner or autoregressive action-token generation. [Knowledge Insulation](https://www.pi.website/research/knowledge_insulation) explains the training-time combination of tokenized and continuous action objectives; tokenized actions are discarded during the described continuous-action inference.

## Runtime compatibility

The isolated environment uses Torch 2.10.0+cu130 from an existing read-only Thor-compatible environment, Transformers 4.53.2 with OpenPI's supplied replacement files, JAX 0.5.3 CPU, Flax 0.10.2 and Orbax 0.11.13. No packages in the existing environment are changed. Because that Torch wheel uses Python 3.10, the adapter aliases `datetime.UTC` to the identical `datetime.timezone.utc` object required by OpenPI's download metadata; model operations are unchanged. All GPU runs must enter through the common admission guard, and this adapter does not itself override GPU ownership checks.
