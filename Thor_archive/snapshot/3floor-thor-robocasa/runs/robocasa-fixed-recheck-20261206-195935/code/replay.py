"""Repeat verified RoboCasa24 fixed-input replay with order balancing."""
import argparse
from contextlib import ExitStack, nullcontext
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time

from clocks import require_fixed


SOURCE = Path(os.environ["TH_OUT"])
sys.path.insert(0, str(SOURCE / "code"))
import thor_robocasa as protocol

SEED = 20261206
REPEATS = 3
MODE_METERS = dict(zip(protocol.PAIRS, ("gr_timing", "xiaomi_timing"), strict=True))


def order_for(conditions, position):
    count = len(conditions)
    cycle, offset = divmod(position, count)
    positions = [0, *[(i + 1) // 2 if i % 2 else count - i // 2 for i in range(1, count)]]
    order = [conditions[(offset + i) % count] for i in positions]
    return order[::-1] if cycle % 2 else order


def schedule(jobs, conditions, iteration):
    jobs = list(jobs)
    Random(SEED + iteration).shuffle(jobs)
    modes = list(conditions)
    Random(SEED + len(conditions)).shuffle(modes)
    for position, job in enumerate(jobs):
        yield job, order_for(modes, position + iteration * len(jobs))


def sample(torch, adapter, observation, job, meter):
    torch.cuda.synchronize()
    if meter is not None:
        meter.reset()
    start = time.perf_counter_ns()
    action = adapter.predict(observation, job)
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    record = dict(started_ns=start, stopped_ns=stop, e2e_ms=(stop - start) / 1e6)
    if meter is not None:
        record.update(meter.values())
    return action, record


def sweep(torch, adapter, out, pair, stage, jobs, modes, plans, observations, references, core, meta):
    meter_file = Path(__file__).with_name(MODE_METERS[pair] + ".py")
    with ExitStack() as profile_stack:
        if stage == "profiled":
            module = protocol.import_file("robocasa_recheck_meter", meter_file)
            meter = module.attach(adapter, torch, profile_stack)
        else:
            meter = None
        warmup = jobs[0]
        for mode in next(schedule(jobs, modes, 0))[1]:
            adapter.configure(plans[mode])
            for _ in range(protocol.WARMUPS):
                sample(torch, adapter, observations[warmup["id"]], warmup, meter)

        for iteration in range(REPEATS):
            path = out / pair / stage / f"repeat-{iteration+1:02d}.json"
            hist = list(schedule(jobs, modes, iteration))
            keys = [(job["id"], mode) for job, order in hist for mode in order]
            if path.is_file():
                previous = protocol.read(path)
                protocol.require(previous["run"] == meta and previous["stage"] == stage
                                 and previous["repeat"] == iteration + 1
                                 and [(r["episode_id"], r["condition"]) for r in previous["samples"]] == keys,
                                 f"Completed stage cannot be resumed: {path}")
                print(f"{pair} {stage} {iteration+1}/{REPEATS} retained {len(keys)} verified samples", flush=True)
                continue
            rows = []
            protocol.require(require_fixed() == meta["clock_limits"], "Thor clock limits changed")
            for pos, (job, order) in enumerate(hist):
                protocol.assert_isolated()
                key = job["id"]
                for slot, mode in enumerate(order):
                    adapter.configure(plans[mode])
                    action, measurement = sample(torch, adapter, observations[key], job, meter)
                    action_digest = protocol.action_sha(action)
                    seed = adapter.noise_seed(job)
                    reference = references[mode][key]
                    protocol.require(
                        action_digest == reference["action_sha256"] and seed == reference["noise_seed"],
                        f"Wrong action or seed: {pair}/{stage}/{mode}/{key}",
                    )
                    rows.append(dict(episode_id=key, condition=mode, order_position=pos,
                                     condition_position=slot, noise_seed=seed, action_sha256=action_digest,
                                     snapshot_sha256=reference["snapshot_sha256"], **measurement))
            protocol.assert_isolated()
            protocol.require(require_fixed() == meta["clock_limits"], "Thor clock limits changed")
            protocol.require([(r["episode_id"], r["condition"]) for r in rows] == keys, "Schedule mismatch")
            core.save(path, dict(run=meta, stage=stage, repeat=iteration+1, samples=rows))
            print(f"{pair} {stage} {iteration+1}/{REPEATS}: {len(rows)} action-matched calls", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", required=True, choices=protocol.PAIRS)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    pair = args.pair
    clock_limits = require_fixed()
    project = Path(os.environ["TH_PROJECT"])
    core = protocol.import_file("robocasa_recheck_bootstrap", project / "runner.py")
    for name in protocol.PAIRS:
        steps, layers, thresholds = core.SPECS[name]
        core.SPECS[name] = (steps, layers, (*thresholds, *protocol.ADDITIONAL_THRESHOLDS[name]))

    protocol.assert_isolated()
    import torch
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    protocol.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 required")
    spec = protocol.verified_plan(core, SOURCE)[pair]
    jobs = spec["eval"]
    modes = protocol.conditions(spec)
    device = protocol.device_info(torch, pair)
    protocol.require(device == protocol.read(SOURCE / pair / "device.json"), f"Runtime changed: {pair}")
    inputs = protocol.snapshots(core, SOURCE, pair, jobs, device)
    plans, digests, references = {}, {}, {}
    for mode in modes:
        plans[mode], digests[mode] = protocol.load_map(core, SOURCE, pair, mode)
        original = protocol.read(SOURCE / pair / "latency" / f"{mode}.json")
        protocol.require(original["input_manifest_sha256"] == protocol.json_sha(inputs)
                         and original["map_sha256"] == digests[mode], f"Missing reference metadata {pair}/{mode}")
        references[mode] = {row["episode_id"]: row for row in original["samples"]}
    code = Path(__file__).resolve().parent
    meta = dict(pair=pair, device=device, input_manifest_sha256=protocol.json_sha(inputs),
                map_sha256=digests, reused_cells={mode: len(cells) for mode, cells in plans.items()},
                source_run=SOURCE.name, steps=core.SPECS[pair][0], jobs=len(jobs), repeats=REPEATS,
                warmups_per_mode_per_pass=protocol.WARMUPS, batch_size=1, order_seed=SEED,
                clock_limits=clock_limits, power_mode=subprocess.check_output(["nvpmodel", "-q"], text=True).strip(),
                code_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in code.glob("*.py")})
    protocol.keep_json(core, args.out / pair / "metadata.json", meta)
    adapter_name = "gr_adapter.py" if pair == protocol.PAIRS[0] else "xr_adapter.py"
    module = protocol.import_file("robocasa_recheck_adapter", SOURCE / "code" / adapter_name)
    with torch.inference_mode(), ExitStack() as stack:
        adapter = module.Adapter(project, core, stack)
        observations = {job["id"]: adapter.load_observation(SOURCE / pair / "latency_inputs" / f"{job['id']}.npz")
                        for job in jobs}
        for stage in ("plain", "profiled"):
            sweep(torch, adapter, args.out, pair, stage, jobs, modes, plans, observations, references, core, meta)


if __name__ == "__main__":
    main()
