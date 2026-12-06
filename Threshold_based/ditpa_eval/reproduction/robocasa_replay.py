"""Replay RoboCasa24 Dense and two-step DiTPA-style reuse on Jetson Thor."""
import argparse
from contextlib import ExitStack
import csv
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import time

from clocks import DOMAINS, require_fixed


PAIR = "gr00t-robocasa"
TASKS = ("PnPCounterToCab", "OpenSingleDoor", "OpenDrawer", "TurnOnStove", "CoffeePressButton")
MODES = ("dense", "ditpa")
LAYERS = 32
STEPS = 4
SKIPPED = (1, 2)
WARMUPS = REPEATS = 3
ORDER_SEED = 20261206
PLANS = {
    "dense": [],
    "ditpa": [(step, layer, branch) for step in SKIPPED for layer in range(LAYERS)
              for branch in ("attn", "mlp")],
}


def active_clocks():
    return {name: int((path / f"{prefix}cur_freq").read_text())
            for name, (path, prefix) in DOMAINS.items()}


def capture_timing(torch, adapter, raw, job, target):
    torch.cuda.synchronize()
    before = active_clocks()
    start = time.perf_counter_ns()
    action = adapter.predict(raw, job)
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    after = active_clocks()
    if before != target or after != target or stop <= start:
        raise RuntimeError(f"Invalid clock or interval at {job['id']}: {before}, {after}")
    return action, dict(started_ns=start, stopped_ns=stop, e2e_ms=(stop - start) / 1e6,
                        clocks_before=before, clocks_after=after)


def ordered(jobs, repeat):
    order = jobs.copy()
    Random(ORDER_SEED + repeat).shuffle(order)
    for position, job in enumerate(order):
        modes = MODES if (repeat * len(jobs) + position) % 2 == 0 else MODES[::-1]
        yield job, modes


def run(out):
    source = Path(os.environ["TH_OUT"])
    project = Path(os.environ["TH_PROJECT"])
    sys.path.insert(0, str(source / "code"))
    import thor_robocasa as protocol
    import torch

    clock_limits = require_fixed()
    target = {name: value["max"] for name, value in clock_limits.items()}
    protocol.assert_isolated()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 are required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    core = protocol.import_file("robocasa_ditpa_core", project / "runner.py")
    plan = protocol.read(source / "plan.json")[PAIR]["eval"]
    jobs = [job for job in plan if job["task"] in TASKS and job["seed"] == 0]
    if tuple(job["task"] for job in jobs) != TASKS:
        raise ValueError("RoboCasa24 source task selection changed")
    device = protocol.device_info(torch, PAIR)
    if device != protocol.read(source / PAIR / "device.json"):
        raise ValueError("Runtime differs from prior RoboCasa24 replay")
    base = source / PAIR
    inputs = protocol.read(base / "latency_inputs/manifest.json")
    dense = protocol.read(base / "latency/dense.json")
    if dense["steps"] != STEPS or dense["input_manifest_sha256"] != protocol.json_sha(inputs):
        raise ValueError("Dense reference disagrees with frozen input manifest")
    reference = {row["episode_id"]: row for row in dense["samples"]}
    adapter_module = protocol.import_file("robocasa_ditpa_adapter", source / "code/gr_adapter.py")
    snapshots = {}
    raw = {}
    for job in jobs:
        key = job["id"]
        path = base / "latency_inputs" / f"{key}.npz"
        record = inputs[key]
        if protocol.sha(path) != record["snapshot_sha256"] or any(
            reference[key][field] != value for field, value in record.items()
        ):
            raise ValueError(f"RoboCasa24 snapshot mismatch for {key}")
        obs = adapter_module.Adapter.load_observation(path)
        if adapter_module.Adapter.observation_sha256(obs) != record["initial_observation"]:
            raise ValueError(f"RoboCasa24 observation hash mismatch for {key}")
        snapshots[key] = dict(**record, task=job["task"], seed=job["seed"],
                              noise_seed=reference[key]["noise_seed"],
                              dense_action_sha256=reference[key]["action_sha256"])
        raw[key] = obs

    verification_file = project / "groot16-robocasa/checkpoint-verification.json"
    metadata = dict(
        pair=PAIR, source_run=source.name, tasks=list(TASKS), batch_size=1, native_steps=STEPS,
        layers=LAYERS, anchor_step=0, reused_steps=list(SKIPPED),
        warmups_per_condition=WARMUPS, repeats=REPEATS, order_seed=ORDER_SEED,
        active_clock_limits=clock_limits, device={k: v for k, v in device.items() if k not in ("hostname", "gpu_uuid")},
        power_mode=subprocess.check_output(["nvpmodel", "-q"], text=True).strip(),
        checkpoint_reference=protocol.read(verification_file), inputs=snapshots,
    )
    protocol.keep_json(core, out / "metadata.json", metadata)
    print(f"{PAIR}: {len(jobs)} verified seed-0 snapshots. Loading GR00T checkpoint.", flush=True)

    with ExitStack() as stack, torch.inference_mode():
        adapter = adapter_module.Adapter(project, core, stack)
        first = jobs[0]
        counts = {}
        calls = []

        def count_call(*_):
            calls.append(1)

        handle = adapter.action_module.register_forward_pre_hook(count_call)
        try:
            for mode in MODES:
                adapter.configure(PLANS[mode])
                calls.clear()
                adapter.predict(raw[first["id"]], first)
                if len(calls) != STEPS or adapter.controller.reused != len(PLANS[mode]):
                    raise ValueError(f"Unexpected GR00T schedule for {mode}")
                counts[mode] = dict(dit_calls=len(calls), cached_branches=adapter.controller.reused)
        finally:
            handle.remove()
        for mode in MODES:
            adapter.configure(PLANS[mode])
            for _ in range(WARMUPS):
                adapter.predict(raw[first["id"]], first)
        torch.cuda.synchronize()
        print(f"{PAIR}: branch audit {counts}. Starting E2E calls.", flush=True)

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
                        adapter.configure(PLANS[mode])
                        action, elapsed = capture_timing(torch, adapter, raw[key], job, target)
                        rows.append(dict(
                            episode_id=key, condition=mode, repeat=repeat + 1, condition_position=slot,
                            noise_seed=adapter.noise_seed(job), action_sha256=protocol.action_sha(action),
                            snapshot_sha256=snapshots[key]["snapshot_sha256"],
                            reused_branches=adapter.controller.reused, **elapsed,
                        ))

            if [(r["episode_id"], r["condition"], r["condition_position"]) for r in rows] != keys:
                raise ValueError(f"Unexpected replay schedule at {path}")
            for row in rows:
                key, mode = row["episode_id"], row["condition"]
                record = snapshots[key]
                digest = row["action_sha256"]
                if (row["repeat"] != repeat + 1 or row["noise_seed"] != record["noise_seed"]
                        or row["snapshot_sha256"] != record["snapshot_sha256"]
                        or row["clocks_before"] != target or row["clocks_after"] != target
                        or row["reused_branches"] != len(PLANS[mode])
                        or observed.setdefault((key, mode), digest) != digest
                        or (mode == "dense" and digest != record["dense_action_sha256"])):
                    raise ValueError(f"E2E sample validation failed for {key}/{mode}")
            if require_fixed() != clock_limits:
                raise RuntimeError("Thor clock limits changed")
            protocol.assert_isolated()
            if not path.exists():
                core.save(path, rows)
            samples.extend(rows)
            print(f"{PAIR}: repeat {repeat+1}/{REPEATS}, {len(samples)}/30 verified calls", flush=True)

    core.save(out / "replay.json", dict(settings=metadata, branch_audit=counts, reuse_plan=PLANS, samples=samples))
    times = {mode: [row["e2e_ms"] for row in samples if row["condition"] == mode] for mode in MODES}
    dense_ms = median(times["dense"])
    summary = []
    for mode in MODES:
        p50 = median(times[mode])
        reused = len(PLANS[mode])
        summary.append(dict(
            pair=PAIR, condition=mode, task_count=len(jobs), repeats=REPEATS, samples=len(times[mode]),
            active_gpu_clocks_verified=True, native_steps=STEPS, reused_step_count=reused // (LAYERS * 2),
            fresh_branches_per_call=STEPS * LAYERS * 2 - reused, reused_branches_per_call=reused,
            e2e_p50_ms=p50, speedup_vs_dense=dense_ms / p50,
        ))
        print(f"{mode}: {len(times[mode])} calls, E2E P50 {p50:.3f} ms", flush=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
