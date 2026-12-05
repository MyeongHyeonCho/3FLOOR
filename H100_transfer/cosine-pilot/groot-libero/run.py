"""Collect a dense native four-step GR00T N1.6 LIBERO rollout for the cosine pilot."""

from contextlib import ExitStack
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
N16 = PROJECT / "groot/n16"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(N16))

from execution import make_policy
from run_libero import episodes, start_simulators

SUITE = "libero_spatial"
TASK = 0
INIT = 0


def main():
    start = time.perf_counter()
    policy, controller = make_policy(SUITE)
    from cosine_pilot import BranchCosineRecorder

    checkpoint = json.loads((N16 / "checkpoints/libero/config.json").read_text())
    protocol = json.loads((N16 / "protocol.json").read_text())
    steps = checkpoint["num_inference_timesteps"]
    assert steps == controller.head.num_inference_timesteps == 4
    controller.configure(steps, [])
    modules = [(layer, branch, module)
               for layer, block in enumerate(controller.blocks)
               for branch, module in (("attn", block.attn1), ("mlp", block.ff))]
    assert len(modules) == 64
    partial = OUT / "samples.partial.csv"
    with ExitStack() as stack:
        cons = start_simulators(stack, 1)
        recorder = stack.enter_context(BranchCosineRecorder(modules, steps, partial))
        observed_action = recorder.wrap(policy.get_action)
        prompts = set()

        def record(observation, *args, **kwargs):
            prompts.add(observation["language"][policy.language_key][0][0])
            return observed_action(observation, *args, **kwargs)

        policy.get_action = record
        result, _ = next(episodes(cons, [(SUITE, TASK, INIT, False)], policy, controller, lambda: False))
    assert recorder.calls == result["n_calls"] and result["reused_cells_total"] == 0
    archived_path = N16 / "results/libero/S4/libero_spatial/episodes.jsonl"
    archived = next(r for r in map(json.loads, archived_path.open()) if r["task"] == TASK and r["init"] == INIT)
    paired_match = all(result[k] == archived[k] for k in ("seed", "success", "env_steps", "n_calls"))
    if not paired_match:
        raise RuntimeError("Pilot diverged from the previously evaluated dense native episode")
    keys = set()
    with partial.open() as f:
        for r in csv.DictReader(f):
            key = (int(r["call"]), int(r["layer"]), r["branch"], int(r["ref_step"]), int(r["step"]))
            if key in keys or not -1.000001 <= float(r["cosine"]) <= 1.000001:
                raise ValueError(f"Duplicate key or invalid cosine at {key}")
            keys.add(key)
    expected_keys = {(call, layer, branch, j, k) for call in range(recorder.calls)
                     for layer, branch, _ in modules for j, k in itertools.combinations(range(steps), 2)}
    if keys != expected_keys:
        raise RuntimeError(f"Invalid recorded key set: {len(keys)}, expected {len(expected_keys)}")
    assert len(prompts) == 1
    metadata = {
        "model": "GR00T N1.6", "benchmark": "LIBERO-Spatial", "task": "libero_spatial:0",
        "suite": SUITE, "task_id": TASK, "init": INIT, "task_instruction": next(iter(prompts)),
        "checkpoint": protocol["model"], "checkpoint_revision": protocol["revision"],
        "upstream_revision": protocol["upstream_revision"], "seed": result["seed"],
        "steps": steps, "native_steps": steps, "full_steps": steps, "policy_batch": 1,
        "layers": len(controller.blocks), "branches": ["attn", "mlp"], "observations": recorder.calls,
        "calls": recorder.calls, "sample_rows": len(keys), "env_steps": result["env_steps"],
        "max_env_steps": result["max_steps"], "success": result["success"], "reused_cells": 0,
        "source": "Fresh end-to-end LIBERO simulator rollout, checkpoint-native four dense Euler steps, ten actions per call.",
        "same_outcome_and_length_as_archived_S4": paired_match, "source_rollout_dir": str(archived_path.parent),
        "rollout_seconds": result["rollout_s"], "elapsed_seconds": time.perf_counter() - start,
        "cosine_precision": "FP32 vector normalization, elementwise multiplication and sum; policy precision unchanged.",
        "recorder_sha256": hashlib.sha256((PROJECT / "cosine_pilot.py").read_bytes()).hexdigest(),
        "branches_observed": {"attn": "BasicTransformerBlock.attn1 output", "mlp": "BasicTransformerBlock.ff output"},
        "observation_shape_policy": "One live simulator observation per call",
    }
    tmp = OUT / "metadata.partial.json"
    tmp.write_text(json.dumps(metadata, indent=2) + "\n")
    partial.replace(OUT / "samples.csv")
    tmp.replace(OUT / "metadata.json")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
