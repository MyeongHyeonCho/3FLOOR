"""Compare native and reuse-map pi0.5 request latency on one CUDA device."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


ARCHIVE_THOR = Path(__file__).resolve().parents[1] / "3FLOOR" / "thor"
STATE = "observation.state"
TOKENS = "observation.language.tokens"
MASK = "observation.language.attention_mask"
MAP_VARIANTS = (
    ("naive_vla", "Naive VLA", False, None),
    ("dense_const_time", "Dense + const_time", False, "const_time"),
    ("m40_reuse", "M_40 reuse", True, None),
    ("m40_const_time", "M_40 + const_time", True, "const_time"),
)


@dataclass
class Observation:
    cameras: dict[str, torch.Tensor]
    state: torch.Tensor
    instruction: str
    noise: torch.Tensor
    expected: dict
    action_ref: torch.Tensor

    def host_batch(self):
        batch = {key: image.permute(2, 0, 1).contiguous().float().div_(255)
                 for key, image in self.cameras.items()}
        return {**batch, STATE: self.state, "task": self.instruction}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha256(stream)


def _sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def load_config_and_processors(checkpoint, vocabulary, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05 import processor_pi05  # noqa: F401 (registers the pi0.5 prompt step)
    from transformers import GemmaTokenizer

    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.type != "pi05" or config.num_inference_steps != 10 or config.dtype != "bfloat16":
        raise ValueError("Expected the 10-step bf16 pi0.5 LIBERO checkpoint")
    config.device = device
    config.compile_model = False
    tokenizer = GemmaTokenizer(str(vocabulary), padding_side="right", add_bos_token=True, add_eos_token=False)
    prepare, finish = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=checkpoint,
        preprocessor_overrides={"tokenizer_processor": {"tokenizer": tokenizer}, "device_processor": {"device": device}},
    )
    return config, prepare, finish


def recover_inputs(path, prepare):
    from lerobot.processor.normalize_processor import NormalizerProcessorStep

    normalizer = next(step for step in prepare.steps if isinstance(step, NormalizerProcessorStep))
    feature_type = normalizer.features[STATE].type
    if normalizer.norm_map[feature_type].value != "MEAN_STD":
        raise ValueError("State replay expects the LIBERO checkpoint's MEAN_STD normalization")
    stats = normalizer.state_dict()
    std, mean = (stats[f"{STATE}.{stat}"] for stat in ("std", "mean"))
    observations = []
    for entry in torch.load(path, map_location="cpu", weights_only=True):
        expected = entry["inputs"]
        packed_prompt = expected["task"][0]
        task, sep, _ = packed_prompt.removeprefix("Task: ").rpartition(", State: ")
        if not packed_prompt.startswith("Task: ") or not sep or not packed_prompt.endswith(";\nAction: "):
            raise ValueError("Unexpected pi0.5 prompt layout in the archived observation")
        cameras = {}
        for key, value in expected.items():
            if key.startswith("observation.images."):
                if isinstance(value, dict) and "u8" in value:
                    image = value["u8"]
                    expected[key] = image.float() / 255
                else:
                    image = (value * 255).round().to(torch.uint8)
                    if not torch.equal(image.float() / 255, value):
                        raise ValueError(f"{key} cannot be restored to exact uint8 pixels")
                if image.ndim != 4 or image.shape[:2] != (1, 3):
                    raise ValueError(f"Unexpected shape for {key}: {tuple(image.shape)}")
                cameras[key] = image[0].permute(1, 2, 0).contiguous()
        if len(cameras) != 2:
            raise ValueError("Expected two genuine camera views per observation")
        state = (expected[STATE] * (std + normalizer.eps) + mean).squeeze(0)
        observations.append(Observation(cameras, state, task, entry["noise"], expected, entry["action_ref"]))
    if not observations:
        raise ValueError("No fixture observations found")
    return observations


def verify_inputs(observations, prepare):
    checks = []
    for index, obs in enumerate(observations):
        processed = prepare(obs.host_batch())
        for key in (*obs.cameras, TOKENS, MASK):
            torch.testing.assert_close(processed[key].cpu(), obs.expected[key], rtol=0, atol=0)
        torch.testing.assert_close(processed[STATE].cpu(), obs.expected[STATE], rtol=0, atol=2e-6)
        if processed["task"] != obs.expected["task"]:
            raise ValueError(f"The reconstructed prompt differs from the archive at input {index}")
        checks.append({"input_index": index, "token_count": int(obs.expected[MASK].sum()),
                       "images_tokens_mask_exact": True, "state_max_abs_delta": float(
                           (processed[STATE].cpu() - obs.expected[STATE]).abs().max())})
    return checks


def load_weights(checkpoint, config):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors.torch import load_file
    from transformers.modeling_utils import no_init_weights

    # Match LeRobot's pinned loader while propagating checkpoint/state-dict errors.
    with no_init_weights():
        policy = PI05Policy(config)
    state = load_file(str(checkpoint / "model.safetensors"), device="cpu")
    state = policy._fix_pytorch_state_dict_keys(state, config)
    state = {key if key.startswith("model.") else f"model.{key}": value for key, value in state.items()}
    # Safetensors stores one copy of PaliGemma's tied embedding/output weight.
    prefix = "model.paligemma_with_expert.paligemma."
    embedding = prefix + "model.language_model.embed_tokens.weight"
    head = prefix + "lm_head.weight"
    paligemma = policy.model.paligemma_with_expert.paligemma
    paligemma.tie_weights()
    if embedding not in state and paligemma.model.language_model.embed_tokens.weight is paligemma.lm_head.weight:
        state[embedding] = state[head]
    policy.load_state_dict(state, strict=True)
    return policy.eval()


def variants(policy, map_path, names):
    sys.path.insert(0, str(ARCHIVE_THOR))
    import pi05_reuse_map as reuse

    fixed_map = reuse.load_map(map_path)
    if fixed_map["num_steps"] != policy.config.num_inference_steps:
        raise ValueError("The map and native baseline must use the same denoising schedule")
    native = policy.model.sample_actions
    implementations = []
    for name, label, use_map, opts in MAP_VARIANTS:
        if name not in names:
            continue
        if use_map or opts:
            reuse.apply_reuse_map(policy, fixed_map if use_map else None, exact_opts=opts)
            function = policy.model.sample_actions
        else:
            function = native
        implementations.append((name, label, opts, use_map, function))
    reuse.remove_reuse_map(policy)
    return implementations, fixed_map


def request(observation, prepare, predict, finish):
    batch = prepare(observation.host_batch())
    device_noise = observation.noise.to(batch[STATE].device)
    action = predict(batch, noise=device_noise)
    return finish(action).cpu(), action


class ExpertClock:
    def __init__(self, model):
        self.core = model.paligemma_with_expert
        self.native_forward = self.core.forward
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.prefix_count = 0

    def __enter__(self):
        self.core.forward = self.forward
        return self

    def __exit__(self, *_):
        del self.core.forward

    def forward(self, *args, **kwargs):
        output = self.native_forward(*args, **kwargs)
        if kwargs.get("use_cache") is True and kwargs["inputs_embeds"][1] is None:
            self.start.record()
            self.prefix_count += 1
        return output

    def wrap(self, native_sample_actions):
        def sample_actions(*args, **kwargs):
            self.prefix_count = 0
            output = native_sample_actions(*args, **kwargs)
            self.end.record()
            if self.prefix_count != 1:
                raise RuntimeError(f"Expected one VLM prefix for this request, got {self.prefix_count}")
            return output
        return sample_actions


def summarize_ms(x):
    values = np.asarray(x)
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)), "p95": float(np.percentile(values, 95)),
            "min": float(values.min()), "max": float(values.max())}


def run(policy, prepare, finish, observations, implementations, warmup, iters, time_expert=False):
    result = {name: {"name": name, "label": label, "opts": opts, "reuse_map": use_map, "samples": []}
              for name, label, opts, use_map, _ in implementations}
    num_inputs = len(observations)
    outputs = {}
    clock = ExpertClock(policy.model) if time_expert else None
    with torch.inference_mode(), clock or nullcontext():
        sample_actions = {name: clock.wrap(fn) if clock else fn
                          for name, _, _, _, fn in implementations}
        for round_index in range(warmup + iters):
            measured = round_index >= warmup
            if round_index == warmup:
                wall_start_ns = time.time_ns()
                print("Warm-up complete; recording requests", flush=True)
            iteration = round_index - warmup if measured else round_index
            input_index = iteration % num_inputs
            obs = observations[input_index]
            offset = round_index % len(implementations)
            order = implementations[offset:] + implementations[:offset]
            for name, _, _, _, _ in order:
                policy.model.sample_actions = sample_actions[name]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                host_action, model_action = request(obs, prepare, policy.predict_action_chunk, finish)
                torch.cuda.synchronize()
                total_ms = (time.perf_counter_ns() - start) * 1e-6
                if measured:
                    sample = {"iteration": iteration, "input_index": input_index, "total_ms": total_ms}
                    if clock:
                        sample["expert_ms"] = clock.start.elapsed_time(clock.end)
                    result[name]["samples"].append(sample)
                if round_index < num_inputs:
                    if host_action.device.type != "cpu" or host_action.shape != obs.action_ref.shape:
                        raise RuntimeError(f"Invalid host action shape or placement for {name}: {host_action.shape}, {host_action.device}")
                    if not torch.isfinite(host_action).all():
                        raise RuntimeError(f"Non-finite output for {name} on input {input_index}")
                    outputs[name, input_index] = model_action.float().cpu()
            if measured and ((iteration + 1) % 10 == 0 or iteration + 1 == iters):
                print(f"Measured {iteration + 1}/{iters} requests per configuration", flush=True)
    wall_end_ns = time.time_ns()
    del policy.model.__dict__["sample_actions"]

    for name, record in result.items():
        record["summary_ms"] = summarize_ms([sample["total_ms"] for sample in record["samples"]])
        if clock:
            record["summary_expert_ms"] = summarize_ms([sample["expert_ms"] for sample in record["samples"]])
        record["quality_checks"] = []
        for index, obs in enumerate(observations):
            actual = outputs[name, index]
            naive = outputs["naive_vla", index]
            record["quality_checks"].append({"input_index": index,
                                              "model_action_mse_vs_naive": float((actual - naive).square().mean()),
                                              "model_action_mse_vs_archive": float((actual - obs.action_ref).square().mean())})
    return list(result.values()), wall_start_ns, wall_end_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--sample", type=Path, default=ARCHIVE_THOR / "sample_obs.pt")
    parser.add_argument("--map", dest="map_path", type=Path, default=ARCHIVE_THOR / "maps/final_map.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--configs", nargs="+", choices=[row[0] for row in MAP_VARIANTS],
                        default=[row[0] for row in MAP_VARIANTS])
    parser.add_argument("--verify-inputs-only", action="store_true")
    parser.add_argument("--time-expert", action="store_true",
                        help="Record CUDA-event latency of the denoising loop inside each request")
    args = parser.parse_args()
    if not args.verify_inputs_only and (args.out is None or args.iters < 1 or "naive_vla" not in args.configs):
        parser.error("measuring requires --out, a positive --iters and the naive_vla baseline")
    config, prepare, finish = load_config_and_processors(
        args.checkpoint, args.tokenizer, "cpu" if args.verify_inputs_only else "cuda"
    )
    observations = recover_inputs(args.sample, prepare)
    checks = verify_inputs(observations, prepare)
    print("Fixture verified:", json.dumps(checks), flush=True)
    if args.verify_inputs_only:
        return
    if args.warmup < len(observations):
        parser.error("--warmup must cover every observation")
    torch.backends.cuda.matmul.allow_tf32 = True
    print("Loading checkpoint with strict state-dict checks", flush=True)
    policy = load_weights(args.checkpoint, config)
    implementations, fixed_map = variants(policy, args.map_path, args.configs)
    print(f"Starting {args.warmup} warm-ups and {args.iters} interleaved requests per configuration", flush=True)
    result, wall_start_ns, wall_end_ns = run(
        policy, prepare, finish, observations, implementations, args.warmup, args.iters,
        time_expert=args.time_expert,
    )
    tegra = Path("/etc/nv_tegra_release")
    payload = {
        "metadata": {"device": torch.cuda.get_device_name(), "host": platform.node(),
                     "scope": "Host observation to CPU action chunk",
                     "scope_detail": "In-memory RGB, replayed proprioception and instruction to denormalized host action chunk, including image conversion, CPU tokenization, device transfers and model forward",
                     "scope_excludes": "Image acquisition or decoding, disk I/O, model/calibration setup, communication and environment or robot execution",
                     "checkpoint": str(args.checkpoint.resolve()), "checkpoint_config_sha256": sha256(args.checkpoint / "config.json"),
                     "map_sha256": sha256(args.map_path), "tokenizer_sha256": sha256(args.tokenizer),
                     "input_sha256": sha256(args.sample), "fixture": "LIBERO-Spatial archive replay; state recovered with checkpoint normalization statistics",
                     "optimizer_map_nominal_expert_mac_saving": fixed_map["saved_nominal"], "torch": torch.__version__,
                     "cuda": torch.version.cuda, "lerobot": importlib.metadata.version("lerobot"),
                     "transformers": importlib.metadata.version("transformers"), "tegra": tegra.read_text().strip() if tegra.exists() else None,
                     "mode": "eager", "precision": config.dtype, "tf32_matmul": True, "batch_size": 1,
                     "warmup_per_config": args.warmup, "iters_per_config": args.iters, "distinct_inputs": len(observations),
                     "fixed_noise": True, "sampling_order": "Cyclic observation replay with rotating configuration order",
                     "measurement_started_unix_ns": wall_start_ns, "measurement_ended_unix_ns": wall_end_ns,
                     "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "loaded_weight_state_dict_strict": True},
        "input_checks": checks,
        "configs": result,
    }
    if args.time_expert:
        payload["metadata"]["expert_scope"] = (
            "CUDA-event interval from VLM prefix completion to 10-step denoising output, "
            "including expert scheduling, input/output projections and latent updates"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(args.out)
    for row in result:
        print(row["name"], json.dumps(row["summary_ms"]))
        if args.time_expert:
            print(row["name"], "expert", json.dumps(row["summary_expert_ms"]))


if __name__ == "__main__":
    main()
