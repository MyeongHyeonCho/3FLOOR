"""Replay the verified Thor LIBERO plans at fixed clocks with balanced condition order."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import time

import numpy as np

from clocks import require_fixed


SOURCE = Path(os.environ["TH_OUT"])
sys.path.insert(0, str(SOURCE))
import runner
import time_5090 as original

REPEATS = 3
WARMUPS = 3
SEED = 20261206
PAIRS = {"pi-libero": "pi_timing", "gr00t-libero": "gr_timing"}


def require(ok, text):
    if not ok:
        raise ValueError(text)


def order_for(conditions, position):
    count = len(conditions)
    cycle, offset = divmod(position, count)
    positions = [0, *[(i + 1) // 2 if i % 2 else count - i // 2 for i in range(1, count)]]
    order = [conditions[(offset + i) % count] for i in positions]
    return order[::-1] if cycle % 2 else order


def schedule(cases, conditions, iteration):
    cases = list(cases)
    Random(SEED + iteration).shuffle(cases)
    modes = list(conditions)
    Random(SEED + len(conditions)).shuffle(modes)
    for position, case in enumerate(cases):
        yield case, order_for(modes, position + iteration * len(cases))


def measure(torch, policy, predict, case, meter):
    job, raw, seed, _ = case
    policy.reset()
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    torch.cuda.synchronize()
    if meter is not None:
        meter.reset()
    start = time.perf_counter_ns()
    action = predict(raw, seed)
    torch.cuda.synchronize()
    stop = time.perf_counter_ns()
    require(action.shape == (10, 7) and np.isfinite(action).all() and stop > start, f"Invalid action: {job['id']}")
    data = dict(started_ns=start, stopped_ns=stop, e2e_ms=(stop-start)/1e6)
    if meter is not None:
        data.update(meter.values())
    return sha256(action.tobytes()).hexdigest(), data


def sweep(torch, policy, configure, predict, stage, args, cases, modes, plans, references, meta, isolate):
    with ExitStack() as stack:
        if stage == "profiled":
            path = Path(__file__).with_name(PAIRS[args.pair] + ".py")
            meter = runner.load_module("libero_recheck_meter", path).attach(policy, torch, stack)
        else:
            meter = None
        for mode in next(schedule(cases, modes, 0))[1]:
            configure(plans[mode])
            for _ in range(WARMUPS):
                measure(torch, policy, predict, cases[0], meter)

        for iteration in range(REPEATS):
            path = args.out / args.pair / stage / f"repeat-{iteration+1:02d}.json"
            work = list(schedule(cases, modes, iteration))
            keys = [(case[0]["id"], mode) for case, order in work for mode in order]
            if path.is_file():
                previous = runner.read(path)
                require(previous["run"] == meta and previous["stage"] == stage
                        and previous["repeat"] == iteration + 1
                        and [(r["episode_id"], r["condition"]) for r in previous["samples"]] == keys,
                        f"Invalid completed sweep: {path}")
                print(f"{args.pair} {stage} {iteration+1}/{REPEATS}: retained {len(keys)} matched calls", flush=True)
                continue
            require(require_fixed() == meta["clock_limits"], "Thor frequency settings changed")
            samples = []
            for index, (case, order) in enumerate(work):
                isolate()
                job, _, seed, obs = case
                key = job["id"]
                for slot, mode in enumerate(order):
                    configure(plans[mode])
                    digest, data = measure(torch, policy, predict, case, meter)
                    reference = references[mode][key]
                    require(digest == reference["action_sha256"] and seed == reference["noise_seed"]
                            and obs == reference["initial_observation_sha256"],
                            f"Original action, seed, or observation differs: {args.pair}/{stage}/{mode}/{key}")
                    samples.append(dict(episode_id=key, condition=mode, order_position=index,
                                        condition_position=slot, noise_seed=seed, action_sha256=digest,
                                        initial_observation_sha256=obs, snapshot_sha256=meta["snapshot_sha256"][key],
                                        **data))
            isolate()
            require(require_fixed() == meta["clock_limits"], "Thor frequency settings changed")
            runner.save(path, dict(run=meta, stage=stage, repeat=iteration + 1, samples=samples))
            print(f"{args.pair} {stage} {iteration+1}/{REPEATS}: {len(samples)} matched calls", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, choices=PAIRS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clocks = require_fixed()
    isolate = runner.load_module("libero_recheck_isolation", runner.G / "measure_latency.py").assert_isolated
    isolate()
    import torch

    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Thor CUDA BF16 required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    w = SOURCE / args.pair
    cases = original.get_cases(args.pair, w)
    input_hash = sha256(json.dumps(
        [(job["id"], obs, raw["prompt"], seed) for job, raw, seed, obs in cases],
        ensure_ascii=False, separators=(",", ":"),
    ).encode()).hexdigest()
    snapshots = {job["id"]: runner.digest(w / "latency_inputs" / f"{job['id']}.npz") for job, *_ in cases}
    published_snapshots = runner.read(Path(os.environ["LIBERO_PUBLIC_SNAPSHOTS"]))["models"][args.pair]
    require(snapshots == {row["episode_id"]: row["sha256"] for row in published_snapshots},
            "Saved NPZ SHA does not match original verified manifest")

    steps, _, thresholds = runner.SPECS[args.pair]
    modes = ("dense", *(f"th{threshold}" for threshold in thresholds))
    map_index = runner.read(SOURCE / "map-index.json")
    plans, digests, references = {}, {}, {}
    for mode in modes:
        plans[mode], digests[mode] = runner.static_map(args.pair, w, mode)
        if mode != "dense":
            source_map = map_index[f"{args.pair}/maps/{mode}.json"]
            require(digests[mode] == source_map["sha256"] and len(plans[mode]) == source_map["reused_cells"],
                    f"Map differs from frozen index: {args.pair}/{mode}")
        replay = runner.read(w / "latency" / f"{mode}.json")
        references[mode] = {row["episode_id"]: row for row in original.validate_replay(
            replay, w / "latency" / f"{mode}.json", cases,
            dict(pair=args.pair, condition=mode, input_manifest_sha256=input_hash, map_sha256=digests[mode],
                 reused_cells_per_call=len(plans[mode]), batch_size=1, steps=steps),
        )}

    build = original.pi_predictor if args.pair == "pi-libero" else original.groot_predictor
    with torch.inference_mode():
        policy, configure, check_empty, predict = build()
        runtime = dict(**runner.runtime_metadata(torch), matmul_precision=torch.get_float32_matmul_precision())
        previous_dense = runner.read(w / "latency/dense.json")
        require(all(previous_dense.get(k) == v for k, v in runtime.items()), f"Runtime changed: {args.pair}")
        code = Path(__file__).parent
        meta = dict(pair=args.pair, device=runtime, input_manifest_sha256=input_hash,
                    map_sha256=digests, reused_cells={m: len(plans[m]) for m in modes},
                    snapshot_sha256=snapshots, source_run=SOURCE.name, steps=steps, jobs=len(cases),
                    repeats=REPEATS, warmups_per_mode_per_pass=WARMUPS, batch_size=1, order_seed=SEED,
                    clock_limits=clocks, power_mode=subprocess.check_output(["nvpmodel", "-q"], text=True).strip(),
                    code_sha256={p.name: runner.digest(p) for p in sorted(code.glob("*.py"))})
        metadata = args.out / args.pair / "metadata.json"
        if metadata.is_file():
            require(runner.read(metadata) == meta, f"Metadata changed on resume: {args.pair}")
        else:
            runner.save(metadata, meta)
        if check_empty is not None:
            check_empty(cases[0], configure(plans["dense"]))
            torch.cuda.synchronize()
        for stage in ("plain", "profiled"):
            sweep(torch, policy, configure, predict, stage, args, cases, modes, plans, references, meta, isolate)


if __name__ == "__main__":
    main()
