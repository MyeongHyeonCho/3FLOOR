"""Measure GR00T N1.7 branch reuse on recorded benchmark observations."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from reuse import DiTReuse


PROJECT = Path(__file__).resolve().parent
FRAMEWORK = PROJECT.parents[1] / "deeplearning_cse/final_project"
DATASETS = {
    "libero_spatial": ("libero_sim", "LIBERO-Spatial"),
    "libero_10": ("libero_sim", "LIBERO-10 (Long)"),
    "robocasa_24": ("robocasa_panda_omron", "RoboCasa 24-task Panda Omron"),
}
CHECKPOINT_SOURCES = {
    "libero_spatial": "nvidia/GR00T-N1.7-LIBERO@658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_spatial",
    "libero_10": "nvidia/GR00T-N1.7-LIBERO@658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_10",
    "robocasa_24": "RLobot-jun/gr00t-n1.7-robocasa-bc2-30k@f072a0da13692fe4b80ead524d742e142cafcdd6",
}
VARIANTS = [
    ("naive_vla", "Native GR00T", False, False),
    ("dense_const_time", "Time conditioning", False, True),
    ("reuse", "Static branch reuse", True, False),
    ("reuse_const_time", "Reuse + time conditioning", True, True),
]


def load_adapter(checkpoint, embodiment):
    sys.path.insert(0, str(FRAMEWORK / "src"))
    from groot_adapter import GrootAdapter

    checkpoint = Path(checkpoint).resolve()
    runtime_checkpoint = checkpoint
    if checkpoint == PROJECT / "checkpoints" / "robocasa_24":
        runtime_checkpoint = checkpoint.with_name("robocasa_24_runtime")
    adapter = GrootAdapter(runtime_checkpoint)
    from gr00t.data.embodiment_tags import EmbodimentTag

    adapter.embodiment = EmbodimentTag(embodiment)
    adapter.policy.embodiment_tag = adapter.embodiment
    adapter.policy.modality_configs = adapter.processor.modality_configs[embodiment]
    adapter.policy.language_key = adapter.policy.modality_configs["language"].modality_keys[0]
    adapter.policy.strict = True
    return adapter


def read_inputs(directory, name):
    archives = directory / f"{name}.npz"
    manifest = json.loads((directory / f"{name}.json").read_text())
    rows = manifest if isinstance(manifest, list) else manifest["samples"]
    with np.load(archives, allow_pickle=False) as file:
        columns = {k: file[k] for k in file if k.startswith(("video.", "state.", "language."))}
    if any(len(values) != len(rows) for values in columns.values()):
        raise ValueError("Fixture array and manifest lengths differ")
    observations = []
    for index in range(len(rows)):
        observation = {"video": {}, "state": {}, "language": {}}
        for column, values in columns.items():
            category, key = column.split(".", 1)
            value = values[index:index + 1]
            observation[category][key] = value.tolist() if category == "language" else value
        observations.append(observation)
    return rows, observations


def mac_costs(controller, action_tokens, prefix_tokens):
    """Dense MACs for DiT attention and feed-forward branches."""
    costs = {}
    for index, block in enumerate(controller.blocks):
        attention = block.attn1
        kv = prefix_tokens if attention.is_cross_attention else action_tokens
        q_proj = attention.to_q.in_features * attention.to_q.out_features
        k_proj = attention.to_k.in_features * attention.to_k.out_features
        v_proj = attention.to_v.in_features * attention.to_v.out_features
        out_proj = attention.to_out[0].in_features * attention.to_out[0].out_features
        multiply_attend = 2 * action_tokens * kv * attention.to_q.out_features
        costs[index, "attn"] = action_tokens * (q_proj + out_proj) + kv * (k_proj + v_proj) + multiply_attend
        costs[index, "mlp"] = action_tokens * sum(
            layer.in_features * layer.out_features for layer in block.ff.modules() if isinstance(layer, torch.nn.Linear)
        )
    return costs


def active_action_shape(adapter):
    config = adapter.policy.modality_configs["action"]
    stats = adapter.processor.state_action_processor.statistics[adapter.embodiment.value]["action"]
    dims = sum(np.asarray(stats[key]["mean"]).shape[-1] for key in config.modality_keys)
    return len(config.delta_indices), dims


def calibrate(adapter, controller, observations, indices, target):
    """3FLOOR-style one-cell final-action perturbations, holding the prefix and initial noise fixed."""
    head = adapter.model.action_head
    steps = head.num_inference_timesteps
    cells = list(itertools.product(range(1, steps - 1), range(len(controller.blocks)), ("attn", "mlp")))
    action_steps, action_dims = active_action_shape(adapter)
    error = np.zeros((len(indices), len(cells)), dtype=np.float64)
    costs = []
    for row, index in enumerate(indices):
        adapter.policy_observation = observations[index]
        backbone_input, action_input = adapter.model.prepare_input(adapter.preprocess())
        backbone_output = adapter.model.backbone(backbone_input)
        features = head._encode_features(backbone_output, action_input)
        action_tokens = head.config.action_horizon + features.state_features.shape[1]
        costs.append(mac_costs(controller, action_tokens, features.backbone_features.shape[1]))

        def predict(plan):
            torch.manual_seed(202612050 + index)
            with controller.use(plan):
                out = head.get_action_with_features(
                    features.backbone_features, features.state_features, action_input.embodiment_id,
                    backbone_output, action_input,
                )["action_pred"]
            return out[:, :action_steps, :action_dims].float()

        reference = predict(())
        scores = []
        for cell in cells:
            scores.append((reference - predict((cell,))).square().mean())
        error[row] = torch.stack(scores).cpu().numpy()
        print(f"Calibration {row + 1}/{len(indices)}: {len(cells)} single-cell interventions", flush=True)

    cost = {k: float(np.mean([sample[k] for sample in costs])) for k in costs[0]}
    score = error.mean(axis=0)
    rank = sorted(range(len(cells)), key=lambda i: (score[i] / cost[cells[i][1:]], cells[i]))
    dense = steps * sum(cost.values())
    chosen, saved = [], 0
    for i in rank:
        cell = cells[i]
        cell_cost = cost[cell[1:]]
        if saved >= target * dense:
            break
        if abs(saved + cell_cost - target * dense) <= abs(saved - target * dense):
            chosen.append(cell)
            saved += cell_cost
    if not chosen:
        raise RuntimeError("Calibration selected an empty plan")
    return {"cells": chosen, "calibration_indices": indices, "target_nominal_mac_saving": target,
            "nominal_mac_saving": saved / dense, "denominator": "dense DiT attention + feed-forward MACs",
            "num_steps": steps, "protected_steps": [0, steps - 1], "active_action_shape": [action_steps, action_dims],
            "probes": [{"cell": cell, "mac": cost[cell[1:]], "mean_action_mse": float(score[i]),
                        "per_observation_mse": error[:, i].tolist()} for i, cell in enumerate(cells)]}


def summary(values):
    x = np.asarray(values, dtype=float)
    return {"median": float(np.median(x)), "mean": float(x.mean()), "p90": float(np.percentile(x, 90)),
            "min": float(x.min()), "max": float(x.max())}


def run_latency(adapter, controller, observations, rows, indices, cells, warmup, reps):
    configs = {name: {"name": name, "label": label, "samples": [], "quality": []}
               for name, label, _, _ in VARIANTS}
    for round_index, index in enumerate(list(indices) * (warmup + reps)):
        obs = observations[index]
        measured = round_index >= len(indices) * warmup
        offset = round_index % len(VARIANTS)
        actions = {}
        for name, _, use_map, use_time in VARIANTS[offset:] + VARIANTS[:offset]:
            torch.manual_seed(202612050 + index)
            with controller.use(cells if use_map else (), const_time=use_time, measure_expert=True):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                action, _ = adapter.policy.get_action(obs)
                torch.cuda.synchronize()
                total_ms = (time.perf_counter_ns() - start) / 1e6
                expert_ms = controller.last_expert_ms
            if not 0 < expert_ms < total_ms:
                raise RuntimeError(f"Incorrect timing boundary for {name}: {expert_ms=} {total_ms=}")
            if not all(np.isfinite(value).all() for value in action.values()):
                raise RuntimeError(f"Nonfinite decoded action for {name} fixture {index}")
            actions[name] = action
            if measured:
                configs[name]["samples"].append({
                    "iteration": round_index - len(indices) * warmup, "input_index": index,
                    "task": rows[index].get("task_id", rows[index].get("task")),
                    "total_ms": total_ms, "expert_ms": expert_ms, "reused_cells": controller.last_reused,
                })
        if measured and round_index < len(indices) * (warmup + 1):
            baseline = actions["naive_vla"]
            for name, predicted in actions.items():
                per_key = {k: float(np.mean(np.square(predicted[k] - baseline[k], dtype=np.float64))) for k in baseline}
                configs[name]["quality"].append({"input_index": index, "decoded_action_mse_by_key": per_key,
                                                  "bit_equal_to_native": all(np.array_equal(predicted[k], baseline[k]) for k in baseline)})
        if (round_index + 1) % len(indices) == 0:
            print(f"Replay pass {round_index // len(indices) + 1}/{warmup + reps}", flush=True)

    for record in configs.values():
        record["summary_ms"] = summary([x["total_ms"] for x in record["samples"]])
        record["summary_expert_ms"] = summary([x["expert_ms"] for x in record["samples"]])
    return list(configs.values())


def partitions(rows, max_calibration):
    designated = [i for i, row in enumerate(rows) if row.get("split") in {"calibration", "train"}]
    if designated:
        candidates = [i for i in range(len(rows)) if i not in designated]
    else:
        designated = [i for i, row in enumerate(rows) if row.get("init_index") == 0]
        candidates = [i for i in range(len(rows)) if i not in designated]
    if not designated or not candidates:
        raise ValueError("Provide explicitly separated calibration and evaluation fixtures")
    positions = np.linspace(0, len(designated) - 1, min(max_calibration, len(designated)), dtype=int)
    return [designated[pos] for pos in positions], candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--inputs", type=Path, default=PROJECT / "inputs")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed passes over all evaluation fixtures")
    parser.add_argument("--calibration-count", type=int, default=3)
    parser.add_argument("--target", type=float, default=0.40)
    args = parser.parse_args()
    if args.repeats < 1 or args.calibration_count < 1 or args.warmup < 0 or not 0 < args.target < 0.5:
        parser.error("Require repeats and calibration-count > 0, warmup >= 0, and 0 < target < 0.5")

    embodiment, dataset_label = DATASETS[args.dataset]
    rows, observations = read_inputs(args.inputs, args.dataset)
    selected, evaluation = partitions(rows, args.calibration_count)
    checkpoint = args.checkpoint or PROJECT / "checkpoints" / args.dataset
    print(f"Loading {checkpoint} with {len(selected)} calibration and {len(evaluation)} evaluation observations", flush=True)
    adapter = load_adapter(checkpoint, embodiment)
    adapter.policy.check_observation(observations[evaluation[0]])
    controller = DiTReuse(adapter.model.action_head)
    with torch.inference_mode():
        plan = calibrate(adapter, controller, observations, selected, args.target)
        print(f"Plan: {len(plan['cells'])} cells, {plan['nominal_mac_saving']:.2%} branch MAC saving", flush=True)
        configs = run_latency(adapter, controller, observations, rows, evaluation, plan["cells"], args.warmup, args.repeats)
    output = {"metadata": {
        "dataset": dataset_label, "dataset_id": args.dataset, "device": torch.cuda.get_device_name(),
        "host": platform.node(), "mode": "eager SDPA", "precision": "bfloat16", "batch_size": 1,
        "model": "GR00T N1.7", "checkpoint": str(checkpoint.resolve()), "embodiment": embodiment,
        "runtime_checkpoint": str(adapter.checkpoint),
        "checkpoint_source": CHECKPOINT_SOURCES[args.dataset] if args.checkpoint is None else str(checkpoint.resolve()),
        "checkpoint_training_scope": "4 of 24 tasks" if args.dataset == "robocasa_24" else dataset_label,
        "scope": "Host observation to decoded CPU action chunk",
        "expert_scope": "CUDA events bracketing native denoising loop after one-time visual and state conditioning",
        "num_steps": adapter.model.action_head.num_inference_timesteps,
        "evaluation_cases": len(evaluation), "warmup_per_config": len(evaluation) * args.warmup,
        "fixed_noise": True, "evaluation_indices": evaluation, "torch": torch.__version__,
        "task_data": "Replay of actual benchmark observations", "quality_scope": "Paired action deviation on replay inputs",
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
        "fixtures": rows, "plan": plan, "configs": configs}
    path = PROJECT / "results" / f"{args.dataset}.json"
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(output, indent=2) + "\n")
    temporary.replace(path)
    for row in configs:
        print(row["name"], row["summary_ms"], row["summary_expert_ms"], flush=True)


if __name__ == "__main__":
    main()
