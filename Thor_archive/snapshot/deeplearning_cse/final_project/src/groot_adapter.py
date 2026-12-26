"""Exact GR00T-N1.7 checkpoint inference, with explicit profiling boundaries.

No CUDA work occurs on import. The caller owns GPU admission. A real checkpoint
is mandatory: meta construction only avoids a redundant backbone download and
is followed by exact, complete, shape-checked safetensors assignment.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "944fe70c4fd54e3fcb80a7d7258a328f9c061176"
CHECKPOINT_REVISION = "2fc962b973bccdd5d8ce4f67cc63b264d6886495"
COSMOS_REVISION = "9ce19a195e423419c349abfc86fd07178b230561"


def _import_inference():
    """Import vendor inference modules without the unrelated training registry."""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    vendor = ROOT / "vendor/Isaac-GR00T"
    sys.path.insert(0, str(vendor))
    import gr00t
    if "gr00t.model" not in sys.modules:
        package = types.ModuleType("gr00t.model")
        package.__path__ = [str(vendor / "gr00t/model")]
        package.__package__ = "gr00t.model"
        sys.modules["gr00t.model"] = package
        gr00t.model = package
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.data.embodiment_tags import EmbodimentTag
    return Gr00tN1d7, Gr00tN1d7Processor, Gr00tN1d7Config, EmbodimentTag


class GrootAdapter:
    def __init__(self, checkpoint, device="cuda", attention="sdpa", **options):
        import torch
        from safetensors import safe_open
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        from unittest.mock import patch

        Model, Processor, Config, Tags = _import_inference()
        self.checkpoint = Path(checkpoint).resolve()
        self.device = device
        self.dtype = torch.bfloat16
        self.attention = attention
        self.processor_path = Path(options.get("processor_path", ROOT / "checkpoints/cosmos_reason2_processor"))
        self.checkpoint_config = json.loads((self.checkpoint / "config.json").read_text())
        config = Config(**self.checkpoint_config)
        # Local authenticated Cosmos configuration and tokenizer, unchanged.
        config.use_flash_attention = attention == "flash_attention_2"
        # The final model is entirely BF16, as in official Gr00tPolicy.
        config.backbone_trainable_params_fp32 = False
        qwen_config = Qwen3VLConfig.from_pretrained(self.processor_path, local_files_only=True)
        qwen_config._attn_implementation = attention
        qwen_config.text_config._attn_implementation = attention
        qwen_config.vision_config._attn_implementation = attention

        def construct_backbone(*args, **kwargs):
            return Qwen3VLForConditionalGeneration(copy.deepcopy(qwen_config)).eval()

        # Only skip the backbone's redundant pretrained load; load every actual
        # parameter from the complete GR00T checkpoint immediately afterwards.
        import gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 as processor_module
        original_build_processor = processor_module.build_processor
        def local_processor(model_name, transformers_loading_kwargs):
            return original_build_processor(str(self.processor_path), {"local_files_only": True})
        with patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", side_effect=construct_backbone), patch.object(processor_module, "build_processor", side_effect=local_processor):
            with torch.device("meta"):
                self.model = Model(config, transformers_loading_kwargs={"local_files_only": True})
        index = json.loads((self.checkpoint / "model.safetensors.index.json").read_text())
        expected = set(self.model.state_dict())
        provided = set(index["weight_map"])
        if expected != provided:
            raise RuntimeError(f"Checkpoint key mismatch: missing={sorted(expected-provided)}, unexpected={sorted(provided-expected)}")
        loaded = set()
        checkpoint_dtypes = {}
        for filename in sorted(set(index["weight_map"].values())):
            with safe_open(self.checkpoint / filename, framework="pt", device="cpu") as handle:
                state = {key: handle.get_tensor(key) for key in handle.keys()}
                for key, value in state.items():
                    checkpoint_dtypes[str(value.dtype)] = checkpoint_dtypes.get(str(value.dtype), 0) + value.numel()
                self.model.load_state_dict(state, strict=False, assign=True)
                loaded.update(state)
        if loaded != expected:
            raise RuntimeError("Incomplete checkpoint assignment")
        # assign=True materializes each saved tensor independently. Restore the
        # tied Qwen embedding / LM head only after checking saved values match;
        # this mirrors HF from_pretrained and avoids counting shared weights twice.
        qwen = self.model.backbone.model
        if qwen.config.tie_word_embeddings:
            if not torch.equal(qwen.lm_head.weight, qwen.language_model.embed_tokens.weight):
                raise RuntimeError("Checkpoint disagrees with configured tied embeddings")
            qwen.tie_weights()
        # RoPE frequencies are analytical, non-persistent buffers; reconstruct
        # with the exact official repair, never leave meta/uninitialized data.
        self.model.backbone._reset_rotary_inv_freq()
        meta = [name for name, tensor in list(self.model.named_parameters()) + list(self.model.named_buffers()) if tensor.is_meta]
        if meta:
            raise RuntimeError(f"Unmaterialized tensors: {meta}")
        self.model.eval().requires_grad_(False)
        self.model.to(device=device, dtype=self.dtype)
        self.model.backbone._reset_rotary_inv_freq()
        # Official constructor already installed the input-layout hook. Restore
        # only the assigned convolution weight layout, without duplicate hooks.
        for module in self.model.backbone.model.visual.modules():
            if isinstance(module, torch.nn.Conv3d):
                module.to(memory_format=torch.channels_last_3d)
        self.processor = Processor.from_pretrained(
            self.checkpoint, model_name=str(self.processor_path),
            transformers_loading_kwargs={"local_files_only": True},
            max_action_horizon=config.action_horizon,
        )
        self.processor.eval()
        self.embodiment = Tags.REAL_G1
        # Reuse the native policy's observation helpers without loading a second
        # model. Full policy construction only adds checkpoint loading and checks.
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self.policy = Gr00tPolicy.__new__(Gr00tPolicy)
        self.policy.model = self.model
        self.policy.processor = self.processor
        self.policy.embodiment_tag = self.embodiment
        self.policy.modality_configs = self.processor.modality_configs[self.embodiment.value]
        self.policy.language_key = self.policy.modality_configs["language"].modality_keys[0]
        self.policy.collate_fn = self.processor.collator
        self.original_video = copy.deepcopy(self.processor.modality_configs[self.embodiment.value]["video"])
        self.loading_info = {
            "strict_key_validation": True, "loaded_tensors": len(loaded),
            "missing_keys": [], "unexpected_keys": [],
            "checkpoint_parameter_elements_by_dtype": checkpoint_dtypes,
            "tied_embedding_head_values_checked": bool(qwen.config.tie_word_embeddings),
            "meta_tensors_remaining": [], "random_parameters_used": False,
        }
        self.case_metadata = {}

    def prepare_case(self, num_cameras=1, batch_size=1, steps=4, seed=20261024,
                     history_frames=2, image_size=256, **kwargs):
        import numpy as np
        import torch
        if min(num_cameras, batch_size, steps, history_frames, image_size) < 1:
            raise ValueError("Camera count, batch size, steps, history frames, and resolution must be positive")
        rng = np.random.default_rng(seed)
        cfg = self.processor.modality_configs[self.embodiment.value]
        cfg["video"] = copy.deepcopy(self.original_video)
        cfg["video"].modality_keys = ["ego_view"] + [f"synthetic_view_{i}" for i in range(1, num_cameras)]
        cfg["video"].delta_indices = [0] if history_frames == 1 else list(range(-history_frames + 1, 1))
        if history_frames == 2:
            cfg["video"].delta_indices = list(self.original_video.delta_indices)
        self.observation = {}
        for camera in cfg["video"].modality_keys:
            self.observation[f"video.{camera}"] = rng.integers(0, 256, (batch_size, history_frames, image_size, image_size, 3), dtype=np.uint8)
        stats = self.processor.state_action_processor.statistics[self.embodiment.value]["state"]
        for key in cfg["state"].modality_keys:
            # Plausible deterministic mean state, with valid identity ROT6D.
            value = np.asarray(stats[key]["mean"], dtype=np.float32).copy()
            if "eef" in key and value.size == 9:
                value[3:] = [1, 0, 0, 0, 1, 0]
            self.observation[f"state.{key}"] = np.broadcast_to(value, (batch_size, 1, value.size)).copy()
        language_key = cfg["language"].modality_keys[0]
        self.observation[language_key] = ["Pick up the red cube and place it on the plate."] * batch_size
        self.policy_observation = {
            "video": {k.removeprefix("video."):v for k,v in self.observation.items() if k.startswith("video.")},
            "state": {k.removeprefix("state."):v for k,v in self.observation.items() if k.startswith("state.")},
            "language": {language_key:[[s] for s in self.observation[language_key]]},
        }
        self.model.action_head.num_inference_timesteps = int(steps)
        self.model.config.num_inference_timesteps = int(steps)
        torch.manual_seed(seed)
        processed = self.preprocess()
        grids = processed["image_grid_thw"].tolist()
        self.case_metadata = {
            "batch_size": batch_size, "num_cameras": num_cameras,
            "history_frames": history_frames, "images_per_sample": num_cameras * history_frames,
            "native_video_configuration": num_cameras == 1 and history_frames == 2,
            "input_source": "deterministic synthetic RGB uint8; checkpoint mean robot state; fixed instruction",
            "embodiment": self.embodiment.value,
            "embodiment_id": int(processed["embodiment_id"][0]),
            "input_resolution": [image_size, image_size],
            "processor_crop_resolution": self.processor.image_crop_size,
            "image_grid_thw": grids,
            "vision_patch_tokens_total_batch": sum(t*h*w for t,h,w in grids),
            "image_tokens_per_sample": (processed["input_ids"] == self.model.backbone.model.config.image_token_id).sum(dim=1).tolist(),
            "vlm_sequence_length": int(processed["input_ids"].shape[1]),
            "valid_tokens_per_sample": processed["attention_mask"].sum(dim=1).tolist(),
            "input_tensor_shapes": {k:list(v.shape) for k,v in processed.items() if hasattr(v,"shape")},
            "steps": steps, "action_horizon": self.model.config.action_horizon,
            "padded_action_dim": self.model.config.max_action_dim,
            "seed": seed,
        }
        return dict(self.case_metadata)

    def preprocess(self):
        from gr00t.data.types import MessageType
        features = []
        for observation in self.policy._unbatch_observation(self.policy_observation):
            step = self.policy._to_vla_step_data(observation)
            features.append(self.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}]))
        return self.collate(features)

    def collate(self, features):
        import torch
        from gr00t.policy.gr00t_policy import _rec_to_dtype
        return _rec_to_dtype(self.policy.collate_fn(features), dtype=torch.bfloat16)["inputs"]

    def postprocess(self, prediction):
        import numpy as np
        array = prediction["action_pred"].float().cpu().numpy()
        decoded = self.processor.decode_action(array, self.embodiment, state=self.policy_observation["state"])
        return {key:value.astype(np.float32) for key,value in decoded.items()}

    def run(self):
        import torch
        with torch.inference_mode():
            inputs = self.preprocess()
            prediction = self.model.get_action(inputs)
            return self.postprocess(prediction)

    def stage_targets(self):
        return [
            (self, "preprocess", "preprocess"),
            (self.processor.state_action_processor, "apply_state", "state_normalization"),
            (self.processor, "_get_vlm_inputs", "image_transform_and_template"),
            (self.processor, "_apply_vlm_processing", "chat_template"),
            (self, "collate", "collate_and_tokenize"),
            (self.model, "prepare_input", "input_transfer"),
            (self.model, "get_action", "model_inference"),
            (self.model.action_head, "get_action", "action_head"),
            (self.model.action_head, "_encode_features", "action_conditioning"),
            (self.model.action_head, "get_action_with_features", "denoising_loop"),
            (self.model.action_head.model, "forward", "denoise_step_transformer"),
            (self, "postprocess", "postprocess"),
            (self.processor, "decode_action", "action_denormalization"),
        ]

    def describe(self):
        import importlib.metadata as metadata
        return {
            "model": "GR00T N1.7", "checkpoint": "nvidia/GR00T-N1.7-3B",
            "checkpoint_revision": CHECKPOINT_REVISION, "source_revision": SOURCE_REVISION,
            "backbone_checkpoint": "nvidia/Cosmos-Reason2-2B", "backbone_revision": COSMOS_REVISION,
            "device": str(self.device), "dtype": str(self.dtype), "attention": self.attention,
            "attention_runtime_config": {
                "vision": self.model.backbone.model.visual.config._attn_implementation,
                "language": self.model.backbone.model.language_model.config._attn_implementation,
                "dit_processors": sorted({type(block.attn1.processor).__name__ for block in self.model.action_head.model.transformer_blocks}),
                "vl_adapter_processors": sorted({type(block.attn1.processor).__name__ for block in self.model.action_head.vl_self_attention.transformer_blocks}),
                "note": "Requested/configured runtime dispatch; actual CUDA kernel is identified from CUPTI trace after GPU admission.",
            },
            "compile": False, "implementation": "official PyTorch eager inference with SDPA override",
            "loading": self.loading_info, "checkpoint_config": self.checkpoint_config,
            "parameter_count": sum(p.numel() for p in self.model.parameters()),
            "runtime_versions": {k:metadata.version(k) for k in ["torch","torchvision","transformers","diffusers","albumentations","numpy"]},
            "vision_transformer_blocks": len(self.model.backbone.model.visual.blocks),
            "language_transformer_blocks": len(self.model.backbone.model.language_model.layers),
            "diffusion_transformer_blocks": len(self.model.action_head.model.transformer_blocks),
            "vl_adapter_transformer_blocks": len(self.model.action_head.vl_self_attention.transformer_blocks),
            "case": self.case_metadata,
            "scope": "CPU observation preprocessing + host/device preparation + official full VLA inference + D2H + action denormalization; excludes model loading, disk I/O, transport, control execution",
            "modifications_from_official_policy": [
                "SDPA explicitly selected instead of checkpoint's FlashAttention2 preference; no architecture or trained weights changed.",
                "Exact complete GR00T checkpoint loaded through meta+assign with strict key/shape validation and verified tied weights; avoids redundant Cosmos pretrained weight download.",
                "Inference modules imported without training registry side effects; Python3.10 and torch2.10+cu130 reused from the same read-only base runtime as pi0.5, instead of official Python3.12/torch2.9 environment.",
                "Input and output preprocessing follow official Gr00tPolicy._get_action via native VLAStepData, processor, collator, BF16 conversion and FP32 decode; network serving and input validation wrapper are excluded.",
            ],
            "denoise_step_timing_scope": "Per-step DiT transformer forward only; action encoder, positional embedding, action decoder and Euler update are separate siblings within denoising_loop, not included in denoise_step_transformer.",
            "steps_scope": "DiT only",
        }


def build_adapter(checkpoint, device="cuda", **options):
    return GrootAdapter(checkpoint, device=device, **options)
