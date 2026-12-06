"""Measure native five- and four-step Xiaomi RoboCasa24 replay on Jetson Thor."""
import argparse
from contextlib import ExitStack
import csv
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys

from clocks import require_fixed
from robocasa_replay import ORDER_SEED, REPEATS, WARMUPS, capture_timing, ordered


PAIR = "xiaomi-robocasa"
STEPS = {"dense": 5, "ditpa": 4}
TASK_COUNT = 5


def run(out):
    source = Path(os.environ["TH_OUT"])
    project = Path(os.environ["TH_PROJECT"])
    sys.path.insert(0, str(source / "code"))
    import numpy as np
    import thor_robocasa as protocol
    import torch

    limits = require_fixed()
    target = {name: value["max"] for name, value in limits.items()}
    protocol.assert_isolated()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    core = protocol.import_file("xiaomi_ditpa_core", project / "runner.py")
    pool = protocol.read(source / "plan.json")[PAIR]["eval"]
    if len(pool) != 24 or any(job["seed"] != 0 for job in pool):
        raise ValueError("Expected the 24 verified seed-0 RoboCasa24 observations")
    jobs = Random(ORDER_SEED).sample(pool, TASK_COUNT)
    device = protocol.device_info(torch, PAIR)
    if device != protocol.read(source / PAIR / "device.json"):
        raise ValueError("Runtime differs from prior Xiaomi RoboCasa24 replay")

    base = source / PAIR
    inputs = protocol.read(base / "latency_inputs/manifest.json")
    dense = protocol.read(base / "latency/dense.json")
    if dense["steps"] != STEPS["dense"] or dense["input_manifest_sha256"] != protocol.json_sha(inputs):
        raise ValueError("Dense reference disagrees with frozen input manifest")
    reference = {row["episode_id"]: row for row in dense["samples"]}
    module = protocol.import_file("xiaomi_ditpa_adapter", source / "code/xr_adapter.py")
    if module.STEPS != STEPS["dense"]:
        raise ValueError("Unexpected native Xiaomi schedule")
    snapshots = {}
    observations = {}
    for job in jobs:
        key = job["id"]
        record = inputs[key]
        path = base / "latency_inputs" / f"{key}.npz"
        if protocol.sha(path) != record["snapshot_sha256"] or any(
            reference[key][field] != value for field, value in record.items()
        ):
            raise ValueError(f"RoboCasa24 snapshot mismatch for {key}")
        with np.load(path, allow_pickle=False) as archive:
            if archive["initial_observation_sha256"].item() != record["initial_observation"]:
                raise ValueError(f"RoboCasa24 observation hash mismatch for {key}")
        observations[key] = module.Adapter.load_observation(path)
        snapshots[key] = dict(**record, task=job["task"], seed=job["seed"],
                              noise_seed=reference[key]["noise_seed"],
                              dense_action_sha256=reference[key]["action_sha256"])

    verified = (project / "xiaomi/checkpoint-verification.txt").read_text().splitlines()
    metadata = dict(
        pair=PAIR, source_run=source.name, tasks=[job["task"] for job in jobs],
        task_selection_seed=ORDER_SEED, native_steps=STEPS["dense"], steps_by_condition=STEPS,
        branch_reuse=False, batch_size=1, repeats=REPEATS, warmups_per_condition=WARMUPS,
        order_seed=ORDER_SEED, active_clock_limits=limits,
        device={k: v for k, v in device.items() if k not in ("hostname", "gpu_uuid")},
        power_mode=subprocess.check_output(["nvpmodel", "-q"], text=True).strip(),
        checkpoint_reference=dict(line.split() for line in verified), inputs=snapshots,
    )
    protocol.keep_json(core, out / "metadata.json", metadata)
    print(f"{PAIR}: {TASK_COUNT} verified seed-0 snapshots. Loading checkpoint.", flush=True)

    with ExitStack() as stack, torch.inference_mode():
        adapter = module.Adapter(project, core, stack)
        adapter.configure([])
        first = jobs[0]
        calls = []
        audit = {}
        handle = adapter.action_module.register_forward_pre_hook(lambda *_: calls.append(1))
        try:
            for mode, steps in STEPS.items():
                module.STEPS = steps
                calls.clear()
                adapter.predict(observations[first["id"]], first)
                if len(calls) != steps or adapter.cells:
                    raise ValueError(f"Unexpected Xiaomi denoising schedule for {mode}")
                audit[mode] = dict(dit_calls=len(calls), cached_branches=0)
        finally:
            handle.remove()

        for steps in STEPS.values():
            module.STEPS = steps
            for _ in range(WARMUPS):
                adapter.predict(observations[first["id"]], first)
        torch.cuda.synchronize()
        print(f"{PAIR}: denoising audit {audit}. Starting E2E calls.", flush=True)

        observed = {}
        samples = []
        for repeat in range(REPEATS):
            path = out / f"repeat-{repeat+1:02d}.json"
            schedule = list(ordered(jobs, repeat))
            keys = [(job["id"], mode, slot) for job, modes in schedule for slot, mode in enumerate(modes)]
            if path.exists():
                rows = protocol.read(path)
                print(f"{PAIR}: retained repeat {repeat+1}/{REPEATS}.", flush=True)
            else:
                rows = []
                for job, modes in schedule:
                    protocol.assert_isolated()
                    key = job["id"]
                    for slot, mode in enumerate(modes):
                        module.STEPS = STEPS[mode]
                        action, elapsed = capture_timing(torch, adapter, observations[key], job, target)
                        if action.shape != (10, 7) or not np.isfinite(action).all() or adapter.cells:
                            raise ValueError(f"Invalid Xiaomi action or reuse state at {key}/{mode}")
                        rows.append(dict(
                            episode_id=key, condition=mode, repeat=repeat + 1, condition_position=slot,
                            denoising_steps=STEPS[mode], noise_seed=adapter.noise_seed(job),
                            action_sha256=protocol.action_sha(action),
                            snapshot_sha256=snapshots[key]["snapshot_sha256"], **elapsed,
                        ))
            if [(row["episode_id"], row["condition"], row["condition_position"]) for row in rows] != keys:
                raise ValueError(f"Unexpected replay schedule at {path}")
            for row in rows:
                key, mode = row["episode_id"], row["condition"]
                record = snapshots[key]
                digest = row["action_sha256"]
                if (row["repeat"] != repeat + 1 or row["noise_seed"] != record["noise_seed"]
                        or row["snapshot_sha256"] != record["snapshot_sha256"]
                        or row["clocks_before"] != target or row["clocks_after"] != target
                        or row["denoising_steps"] != STEPS[mode]
                        or observed.setdefault((key, mode), digest) != digest
                        or (mode == "dense" and digest != record["dense_action_sha256"])):
                    raise ValueError(f"E2E sample validation failed for {key}/{mode}")
            if require_fixed() != limits:
                raise RuntimeError("Thor clock limits changed")
            protocol.assert_isolated()
            if not path.exists():
                core.save(path, rows)
            samples.extend(rows)
            print(f"{PAIR}: repeat {repeat+1}/{REPEATS}, {len(samples)}/30 verified calls", flush=True)

    core.save(out / "replay.json", dict(settings=metadata, branch_audit=audit, samples=samples))
    times = {mode: [row["e2e_ms"] for row in samples if row["condition"] == mode] for mode in STEPS}
    dense_ms = median(times["dense"])
    summary = []
    for mode, steps in STEPS.items():
        p50 = median(times[mode])
        summary.append(dict(
            pair=PAIR, condition=mode, task_count=len(jobs), repeats=REPEATS, samples=len(times[mode]),
            active_gpu_clocks_verified=True, native_steps=STEPS["dense"], denoising_steps=steps,
            reused_step_count=0, e2e_p50_ms=p50, speedup_vs_dense=dense_ms / p50,
        ))
        print(f"{mode}: {len(times[mode])} calls, {steps} steps, E2E P50 {p50:.3f} ms", flush=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
