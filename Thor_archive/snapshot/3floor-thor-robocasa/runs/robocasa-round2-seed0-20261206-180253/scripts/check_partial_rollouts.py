#!/usr/bin/env python3
"""Validate committed RoboCasa rollout and replay artifacts while the run continues."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


SPECS = {
    "gr00t-robocasa": (4, 32, ("0.98", "0.96", "0.94", "0.92", "0.90", "0.88", "0.86", "0.82", "0.78")),
    "xiaomi-robocasa": (5, 36, ("0.96", "0.94", "0.92", "0.90", "0.88", "0.86", "0.84", "0.82", "0.80", "0.76", "0.72")),
}
INPUT_FIELDS = ("snapshot_sha256", "initial_observation", "initial_state", "instruction")


def require(condition, path, detail):
    if not condition:
        raise ValueError(f"{path}: {detail}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def finalized_files(folder, extension):
    return sorted(
        path for path in folder.rglob(f"*.{extension}")
        if path.is_file() and not path.name.startswith(".")
        and not path.stem.endswith((".partial", ".tmp"))
    )


def positive_ms(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_snapshot(path, pair, row):
    require(path.is_file() and sha256(path) == row["snapshot_sha256"], path, "Dense NPZ is missing or has a bad SHA-256")
    with np.load(path, allow_pickle=False) as observation:
        if pair == "gr00t-robocasa":
            cameras = sorted(name for name in observation.files if name.startswith("video."))
            require(bool(cameras), path, "Dense NPZ contains no camera frames")
            digest = hashlib.sha256()
            for name in cameras:
                pixels = observation[name]
                require(pixels.dtype == np.uint8 and pixels.ndim >= 3 and pixels.size > 0, path, f"Invalid camera {name}")
                digest.update(pixels.tobytes())
            initial_observation = digest.hexdigest()
            instruction = observation["annotation.human.action.task_description"].item()
        else:
            images = observation["images"]
            proprio = observation["proprio"]
            require(images.shape == (3, 256, 256, 3) and images.dtype == np.uint8, path, "Invalid Xiaomi camera array")
            require(proprio.shape == (8,) and np.isfinite(proprio).all(), path, "Invalid Xiaomi proprioception")
            initial_observation = observation["initial_observation_sha256"].item()
            instruction = observation["instruction"].item()
    require(initial_observation == row["initial_observation"] and instruction == row["instruction"],
            path, "Dense NPZ differs from its rollout observation or instruction")


def check_pair(root, pair, spec, map_index):
    base = root / pair
    steps, layers, thresholds = SPECS[pair]
    jobs = spec["eval"]
    keys = [job["id"] for job in jobs]
    jobs_by_id = {job["id"]: job for job in jobs}
    require(len(jobs) == len(jobs_by_id) == len({job["task"] for job in jobs}) == 24,
            root / "plan.json", f"{pair} must have 24 unique task keys")
    require(all(job["seed"] == 0 and job["id"] == f'{job["task"]}_s000' and job["cap"] > 0
                for job in jobs), root / "plan.json", f"{pair} task IDs, seeds or horizons differ")
    require(spec["thresholds"] == list(thresholds), root / "plan.json", f"{pair} threshold order differs")
    noise_seeds = {key: (1000 * index if pair == "gr00t-robocasa" else 42) for index, key in enumerate(keys)}
    modes = ["dense", *(f"th{threshold}" for threshold in thresholds)]
    map_fields = {"dense": (None, 0)}
    for mode in modes[1:]:
        path = base / "maps" / f"{mode}.json"
        index = map_index[path.relative_to(root).as_posix()]
        reuse = read_json(path)
        require((reuse["pair"], reuse["threshold"], reuse["steps"], reuse["layers"]) == (pair, mode[2:], steps, layers),
                path, "Map identity differs")
        require(index["condition"] == mode and index["sha256"] == sha256(path)
                and index["reuse_cells"] == len(reuse["plan"]), path, "Map SHA or reuse count differs")
        map_fields[mode] = (index["sha256"], index["reuse_cells"])

    # Snapshot the replay file list before reading rollouts. Replay files are committed
    # after Dense observations, so newer rollouts cannot cause a missing-ancestor race.
    inputs_dir = base / "latency_inputs"
    manifest_path = inputs_dir / "manifest.json"
    has_manifest = manifest_path.is_file()
    replay_paths = {metric: finalized_files(base / folder, "json")
                    for metric, folder in (("e2e", "latency"), ("action", "component"))}
    rollout_files = finalized_files(base / "eval", "json")
    device_path = base / "device.json"
    device = read_json(device_path) if device_path.is_file() else None

    outcomes = {mode: {} for mode in modes}
    for path in rollout_files:
        relative = path.relative_to(base / "eval")
        require(len(relative.parts) == 2 and path.parent.name in outcomes and path.stem in jobs_by_id,
                path, "Unexpected rollout key")
        mode, key = path.parent.name, path.stem
        row = read_json(path)
        require((row["job"], row["condition"], row["steps"], row["noise_seed"], row["map_sha256"])
                == (jobs_by_id[key], mode, steps, noise_seeds[key], map_fields[mode][0]), path, "Rollout identity differs")
        require(row["device"] == device and device is not None and device["pair"] == pair, path, "Rollout device fingerprint differs")
        require(type(row["success"]) is bool and type(row["steps_env"]) is int
                and 0 < row["steps_env"] <= jobs_by_id[key]["cap"] and type(row["calls"]) is int and row["calls"] > 0,
                path, "Invalid rollout completion")
        require(all(is_sha256(row[field]) for field in ("initial_observation", "initial_state", "first_action_sha256"))
                and isinstance(row["instruction"], str) and bool(row["instruction"]), path, "Invalid pairing metadata")
        outcomes[mode][key] = row

    dense = outcomes["dense"]
    inputs = {}
    for key, row in dense.items():
        check_snapshot(inputs_dir / f"{key}.npz", pair, row)
        inputs[key] = {field: row[field] for field in INPUT_FIELDS}
    # A finalized NPZ can briefly precede its rollout JSON during atomic commit.
    snapshots = finalized_files(inputs_dir, "npz")
    for path in snapshots:
        require(path.parent == inputs_dir and path.stem in jobs_by_id, path, "Unexpected Dense snapshot key")
    pending_snapshots = sorted(path.stem for path in snapshots if path.stem not in dense)

    rgb_diffs = []
    paired_initial_states = 0
    for mode in modes[1:]:
        for key, row in outcomes[mode].items():
            if key not in dense:
                continue
            require(all(row[field] == dense[key][field] for field in ("initial_state", "instruction")),
                    f"{pair}/{mode}/{key}", "Initial physical state or instruction differs from Dense")
            paired_initial_states += 1
            if row["initial_observation"] != dense[key]["initial_observation"]:
                rgb_diffs.append(dict(condition=mode, episode_id=key, dense_sha256=dense[key]["initial_observation"],
                                      rollout_sha256=row["initial_observation"]))

    if has_manifest or any(replay_paths.values()):
        require(len(inputs) == 24 and read_json(manifest_path) == inputs, manifest_path, "Dense replay manifest differs")
    replays = {"e2e": {}, "action": {}}
    for metric, paths in replay_paths.items():
        folder = base / ("latency" if metric == "e2e" else "component")
        for path in paths:
            mode = path.stem
            require(path.parent == folder and mode in map_fields, path, "Unexpected replay condition")
            record = read_json(path)
            map_sha, reused = map_fields[mode]
            require((record["pair"], record["condition"], record["map_sha256"], record["reused_cells"],
                     record["steps"], record["device"], record["batch_size"], record["warmups"],
                     record["input_manifest_sha256"])
                    == (pair, mode, map_sha, reused, steps, device, 1, 3, json_sha256(inputs)),
                    path, "Replay identity, settings or input manifest differs")
            require([sample["episode_id"] for sample in record["samples"]] == keys, path, "Replay sample keys or order differ")
            replays[metric][mode] = {}
            for sample in record["samples"]:
                key = sample["episode_id"]
                label = f"{path}/{key}"
                require(all(sample[field] == inputs[key][field] for field in INPUT_FIELDS)
                        and sample["noise_seed"] == noise_seeds[key] and is_sha256(sample["action_sha256"]),
                        label, "Replay input, seed or action digest differs")
                episode = outcomes[mode].get(key)
                if episode and episode["initial_observation"] == inputs[key]["initial_observation"]:
                    require(sample["action_sha256"] == episode["first_action_sha256"],
                            label, "Replay action differs from the first rollout action on the same input")
                if metric == "e2e":
                    require(positive_ms(sample["policy_ms"]), label, "Invalid E2E timing")
                else:
                    require(len(sample["step_ms"]) == steps and all(map(positive_ms, sample["step_ms"]))
                            and positive_ms(sample["component_ms"])
                            and math.isclose(sample["component_ms"], sum(sample["step_ms"]), abs_tol=1e-6, rel_tol=0),
                            label, "Invalid action events or sum")
                replays[metric][mode][key] = sample["action_sha256"]

    paired_modes = replays["e2e"].keys() & replays["action"].keys()
    for mode in paired_modes:
        require(replays["e2e"][mode] == replays["action"][mode], f"{pair}/{mode}", "E2E and action hashes differ")

    return {
        "expected_rollouts": len(jobs) * len(modes),
        "rollouts": sum(map(len, outcomes.values())),
        "rollouts_by_condition": {mode: len(rows) for mode, rows in outcomes.items()},
        "dense_npz_verified": len(inputs),
        "pending_dense_npz": pending_snapshots,
        "paired_initial_states": paired_initial_states,
        "initial_rgb_mismatches": rgb_diffs,
        "e2e_samples": sum(map(len, replays["e2e"].values())),
        "action_samples": sum(map(len, replays["action"].values())),
        "paired_replay_hashes": 24 * len(paired_modes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", help="Include per-condition counts and RGB mismatch digests")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    try:
        plan = read_json(root / "plan.json")
        map_index = read_json(root / "map-index.json")
        require(set(plan) == set(SPECS), root / "plan.json", "Unexpected policy set")
        require(set(map_index) == {f"{pair}/maps/th{value}.json" for pair, (_, _, values) in SPECS.items()
                                   for value in values}, root / "map-index.json", "Unexpected map index key set")
        report = {pair: check_pair(root, pair, plan[pair], map_index) for pair in SPECS}
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for pair, result in report.items():
            expected = result["expected_rollouts"]
            print(f"{pair}: rollouts {result['rollouts']}/{expected}, Dense NPZ {result['dense_npz_verified']}/24, "
                  f"paired state/instruction {result['paired_initial_states']}, "
                  f"RGB differences {len(result['initial_rgb_mismatches'])}, "
                  f"E2E {result['e2e_samples']}/{expected}, action {result['action_samples']}/{expected}, "
                  f"paired replay hashes {result['paired_replay_hashes']}")
            for row in result["initial_rgb_mismatches"]:
                print(f"  RGB {row['condition']}/{row['episode_id']}: "
                      f"Dense={row['dense_sha256']} rollout={row['rollout_sha256']}")


if __name__ == "__main__":
    main()
