"""Measure Dense and DiTPA-style early branch reuse on identical Long inputs."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time

import numpy as np

from capture import TASKS, obs_hash
from clocks import require_fixed

SOURCE = Path(os.environ["TH_OUT"])
sys.path.insert(0, str(SOURCE))
import runner
import time_5090 as original

SKIPS = {"pi-libero": 4, "gr00t-libero": 2}
MODES = ("dense", "ditpa")
REPEATS, WARMUPS, SEED = 3, 3, 20261206


def load_cases(root):
    cases = []
    for record in runner.read(root / "input-manifest.json"):
        path = root / "latency_inputs" / record["snapshot"]
        if runner.digest(path) != record["snapshot_sha256"]:
            raise ValueError(f"Snapshot changed: {path}")
        with np.load(path, allow_pickle=False) as archive:
            raw = {key: np.ascontiguousarray(archive[key]) for key in ("image", "wrist", "pos", "quat", "gripper")}
            raw["prompt"] = str(archive["prompt"].item())
            if (obs_hash(raw) != record["initial_observation_sha256"] or raw["prompt"] != record["prompt"]
                    or int(archive["noise_seed"].item()) != record["noise_seed"]):
                raise ValueError(f"Observation manifest mismatch: {path}")
        cases.append((record, raw))
    if tuple(record["task"] for record, _ in cases) != TASKS:
        raise ValueError("Unexpected Long task selection")
    return cases


def measure(torch, policy, predict, case):
    record, raw = case
    policy.reset()
    torch.manual_seed(record["seed"])
    np.random.seed(record["seed"])
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    actions = predict(raw, record["noise_seed"])
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    if actions.shape != (10, 7) or not np.isfinite(actions).all() or stop <= start:
        raise ValueError(f"Invalid LIBERO action or timing: {record['id']}")
    return dict(episode_id=record["id"], task=record["task"], init=record["init"],
                initial_observation_sha256=record["initial_observation_sha256"],
                snapshot_sha256=record["snapshot_sha256"], noise_seed=record["noise_seed"],
                action_sha256=sha256(actions.tobytes()).hexdigest(),
                e2e_ms=(stop - start) / 1e6, started_ns=start, stopped_ns=stop)


def audit_pi(torch, policy, predict, case, steps, layers, skipped):
    import pi05_reuse_map as reuse

    gemma = policy.model.paligemma_with_expert.gemma_expert.model
    targets = [(layer.self_attn, 0) for layer in gemma.layers] + [(layer.mlp, 1) for layer in gemma.layers]
    calls = []

    def count(branch):
        def hook(*_):
            calls[-1][branch] += 1
        return hook

    forward = reuse._expert_forward

    def tracked_forward(*args, **kwargs):
        calls.append([0, 0])
        return forward(*args, **kwargs)

    with ExitStack() as stack:
        for module, branch in targets:
            stack.callback(module.register_forward_pre_hook(count(branch)).remove)
        reuse._expert_forward = tracked_forward
        stack.callback(setattr, reuse, "_expert_forward", forward)
        measure(torch, policy, predict, case)
    expected = [[0, 0] if step in skipped else [layers, layers] for step in range(steps)]
    if calls != expected:
        raise ValueError(f"Fresh π0.5 attention/MLP calls differ from schedule: {calls}")
    return dict(method="untimed forward hooks on every expert attention and MLP module",
                fresh_attention_mlp_calls_by_step=calls)


def evaluate(pair, out):
    import torch

    clocks = require_fixed()
    isolate = runner.load_module("ditpa_isolation", runner.G / "measure_latency.py").assert_isolated
    isolate()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    cases = load_cases(out)
    steps, layers, _ = runner.SPECS[pair]
    skipped = list(range(1, SKIPS[pair] + 1))
    plan = [(step, layer, branch) for step in skipped for layer in range(layers) for branch in runner.BRANCHES]
    plans = {"dense": [], "ditpa": plan}
    build = original.pi_predictor if pair == "pi-libero" else original.groot_predictor
    with torch.inference_mode():
        policy, configure, check_empty, predict = build()
        runtime = dict(**runner.runtime_metadata(torch), matmul_precision=torch.get_float32_matmul_precision())
        old_dense = runner.read(SOURCE / pair / "latency/dense.json")
        if any(old_dense.get(key) != value for key, value in runtime.items()):
            raise ValueError(f"Original policy runtime does not match {pair}")
        config = dict(pair=pair, batch_size=1, steps=steps, layers=layers, skipped_step_indices=skipped,
                      anchor_step=0, reused_branches_per_call=len(plan), repeats=REPEATS,
                      warmups_per_condition=WARMUPS, input_manifest_sha256=runner.digest(out/"input-manifest.json"),
                      clock_limits=clocks, runtime=runtime,
                      power_mode=subprocess.check_output(["nvpmodel", "-q"], text=True).strip())
        result = out / pair / "replay.json"
        if result.is_file():
            previous = runner.read(result)
            if previous["settings"] != config or len(previous["samples"]) != len(MODES)*len(cases)*REPEATS:
                raise ValueError(f"Invalid completed replay {result}")
            print(f"{pair}: retained {len(previous['samples'])} calls", flush=True)
            return

        if check_empty is not None:
            first, raw = cases[0]
            check_empty((first, raw, first["noise_seed"], first["initial_observation_sha256"]),
                        configure(plans["dense"]))
            torch.cuda.synchronize()
        audit = {}
        for mode in MODES:
            configure(plans[mode])
            if pair == "pi-libero":
                audit[mode] = audit_pi(torch, policy, predict, cases[0], steps, layers,
                                      skipped if mode == "ditpa" else [])
            else:
                audit[mode] = dict(method="native GR00T predictor checks controller reuse count per call",
                                   checked_branches_per_call=len(plans[mode]))
            for _ in range(WARMUPS):
                measure(torch, policy, predict, cases[0])

        samples, observed = [], {}
        for repeat in range(REPEATS):
            order = cases.copy()
            Random(SEED + repeat).shuffle(order)
            for i, case in enumerate(order):
                isolate()
                modes = MODES if (repeat * len(cases) + i) % 2 == 0 else MODES[::-1]
                for slot, mode in enumerate(modes):
                    configure(plans[mode])
                    row = measure(torch, policy, predict, case)
                    key = (mode, row["episode_id"])
                    digest = row["action_sha256"]
                    if observed.setdefault(key, digest) != digest:
                        raise ValueError(f"Action differs between repeats: {pair}/{key}")
                    reference = case[0]["original_dense_action_sha256"].get(pair) if mode == "dense" else None
                    if reference and digest != reference:
                        raise ValueError(f"Original Dense action differs: {pair}/{key}")
                    row.update(condition=mode, repeat=repeat + 1, condition_position=slot,
                               original_dense_action_verified=bool(reference))
                    samples.append(row)
            isolate()
            print(f"{pair}: repeat {repeat+1}/{REPEATS}, {len(samples)} measured calls", flush=True)

        if require_fixed() != clocks:
            raise RuntimeError("Thor clock limits changed mid-evaluation")
        runner.save(result, dict(settings=config, reuse_plan=plan, branch_audit=audit, samples=samples))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", required=True, choices=SKIPS)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    evaluate(args.pair, args.out)
