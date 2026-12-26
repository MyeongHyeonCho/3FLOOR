"""Order-balanced E2E replay of the same saved RoboCasa inputs."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from random import Random
import sys
import time

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "code"))
import thor_robocasa as protocol

MODES = {
    "gr00t-robocasa": ("dense", "th0.90", "th0.88", "th0.86", "th0.82", "th0.78"),
    "xiaomi-robocasa": ("dense", "th0.86", "th0.84", "th0.82", "th0.80", "th0.76", "th0.72"),
}
ROUNDS = 3
SEED = 20261206


def balanced_order(modes, position):
    count = len(modes)
    cycle, shift = divmod(position, count)
    indices = [0, *[(i + 1) // 2 if i % 2 else count - i // 2 for i in range(1, count)]]
    row = [modes[(shift + index) % count] for index in indices]
    if cycle % 2:
        row.reverse()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=MODES, required=True)
    args = parser.parse_args()
    pair = args.pair
    out = root / "diagnostics/interleaved-e2e"
    project = Path(os.environ["TH_PROJECT"])
    core = protocol.import_file("diagnostic_bootstrap", project / "runner.py")
    for name in protocol.PAIRS:
        steps, layers, thresholds = core.SPECS[name]
        core.SPECS[name] = (steps, layers, (*thresholds, *protocol.ADDITIONAL_THRESHOLDS[name]))
    protocol.assert_isolated()
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    protocol.require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Thor CUDA BF16 required")
    jobs = protocol.verified_plan(core, root)[pair]["eval"]
    device = protocol.device_info(torch, pair)
    protocol.require(device == protocol.read(root / pair / "device.json"), f"Runtime changed: {pair}")
    inputs = protocol.snapshots(core, root, pair, jobs, device)
    samples = {}
    modes = MODES[pair]
    plans = {}
    for mode in modes:
        plans[mode] = protocol.load_map(core, root, pair, mode)
        original = protocol.read(root / pair / "latency" / f"{mode}.json")
        protocol.require(original["input_manifest_sha256"] == protocol.json_sha(inputs),
                         f"Source replay input manifest mismatch: {pair}/{mode}")
        samples[mode] = {row["episode_id"]: row for row in original["samples"]}
    meta = dict(pair=pair, device=device, input_manifest_sha256=protocol.json_sha(inputs),
                map_sha256={m: plans[m][1] for m in modes}, seed=SEED, rounds=ROUNDS,
                batch_size=1, warmups_per_mode=protocol.WARMUPS,
                order="one resident policy, deterministic shuffled observations, counterbalanced condition order")
    protocol.keep_json(core, out / pair / "metadata.json", meta)
    original_case_order = list(modes)
    Random(SEED + len(modes)).shuffle(original_case_order)
    adapter_name = "gr_adapter.py" if pair == protocol.PAIRS[0] else "xr_adapter.py"
    module = protocol.import_file("thor_diagnostic_adapter", root / "code" / adapter_name)
    with torch.inference_mode(), ExitStack() as stack:
        adapter = module.Adapter(project, core, stack)
        observations = {
            job["id"]: adapter.load_observation(root / pair / "latency_inputs" / f"{job['id']}.npz")
            for job in jobs
        }
        first = jobs[0]
        for mode in original_case_order:
            adapter.configure(plans[mode][0])
            for _ in range(protocol.WARMUPS):
                adapter.predict(observations[first["id"]], first)
        torch.cuda.synchronize()

        for repeat in range(ROUNDS):
            path = out / pair / f"round-{repeat+1:02d}.json"
            if path.exists():
                previous = protocol.read(path)
                keys = {(row["episode_id"], row["condition"]) for row in previous["samples"]}
                expected = {(job["id"], mode) for job in jobs for mode in modes}
                protocol.require(previous["metadata"] == meta and keys == expected
                                 and len(previous["samples"]) == len(expected), f"Invalid completed diagnostic sweep {path}")
                continue
            order = list(jobs)
            Random(SEED + repeat).shuffle(order)
            round_rows = []
            for position, job in enumerate(order):
                condition_order = balanced_order(original_case_order, position + repeat * len(jobs))
                key = job["id"]
                for slot, mode in enumerate(condition_order):
                    adapter.configure(plans[mode][0])
                    protocol.assert_isolated()
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    action = adapter.predict(observations[key], job)
                    torch.cuda.synchronize()
                    stop = time.perf_counter_ns()
                    digest = protocol.action_sha(action)
                    reference = samples[mode][key]
                    seed = adapter.noise_seed(job)
                    protocol.require(digest == reference["action_sha256"] and seed == reference["noise_seed"],
                                     f"Action or seed differs during diagnostic: {pair}/{mode}/{key}")
                    round_rows.append(dict(episode_id=key, condition=mode, order_position=position,
                                           condition_position=slot, noise_seed=seed, action_sha256=digest,
                                           started_ns=start, stopped_ns=stop, policy_ms=(stop-start)/1_000_000))
            protocol.assert_isolated()
            protocol.keep_json(core, path, dict(metadata=meta, round=repeat+1, samples=round_rows))
            print(f"{pair}: diagnostic sweep {repeat+1}/{ROUNDS}; {len(round_rows)} policies", flush=True)


if __name__ == "__main__":
    main()
