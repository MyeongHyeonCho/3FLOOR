"""Verify the pinned Thor LIBERO protocol and aggregate the measured results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


THRESHOLDS = ("0.98", "0.96", "0.94", "0.92", "0.90", "0.88", "0.86", "0.84", "0.82", "0.80", "0.78")
CONDITIONS = ("dense", *(f"th{value}" for value in THRESHOLDS))
SPECS = {
    "pi-libero": (10, 18, (157, 212, 231, 247, 256, 264, 265, 277, 278, 283, 288)),
    "gr00t-libero": (4, 32, (47, 81, 105, 119, 130, 138, 145, 147, 158, 164, 169)),
}
# The four 5090 artifact manifests at source revision f1ddc401a98c5bc8b90855e26cd4b1218d836bce.
PUBLISHED_MAP_DIGESTS = {
    "pi-libero": (
        "0dda6385e644e17be700ee16277377e419a10221e9610bc48bc73f5a0dba5241",
        "252ee2fbcc7ac9afd918248fae30be0807b76cc6b4182d395a51f448d13a69a4",
        "7d1ce615b2ecfbb5d8b129c09292cc962cfcecb9c3193a407f65ee7e9cce33f0",
        "48b6067bccd3a7b074f1e9286f4724b3cd586e05b82a59de241386e28c5c5334",
        "c02f61fb990c8c86e2b4f340eb70b38881509eab280b55e3519d34032d53499f",
        "f7673dd6f4cf05b401c8e9aa14a7fe49369e31b3db3f6f302ad4496544dfa0a0",
        "ee11b2fc90cf7d8cd2fbdd8d0513fd96fcdbce055df193eb96f21ab9a432a2c0",
        "3a9d4a27e6a09df7a8be5fa6f4ecf94c878e59e37faf239832e3e848c0684525",
        "e79e2c04549cc848d3f1e4af1d1a5aa94b3e9471ef5c565e7c2fa101daeb8a4e",
        "cd809cdecd054d8c1a3d65a9aa95469c4b22bdad1fd9781217f45c57eb1faf2c",
        "ce5093c289ff082bc78b95b75f680b367dba5ecb20695e4d3505893504e36790",
    ),
    "gr00t-libero": (
        "cda79fe8c484729833cd2e74dd5b1c3be3eb0d1c31ba0ce58ce27f007290aabb",
        "391d91615b81c0817685f94cf48efe6efa4df5793dfdbda0607e6b12c342f332",
        "63b432bd2a787323f94dda5735fb3bc124b8fc8988ea27295c00656ff6b541ee",
        "f1fbeb53654e065b1f4a1a1198a36fda35fd9644e4dfbe194c7787de8d75307b",
        "366069e0cc60be6c43cab4dd7493af76facbcf494f4f017909b29ab502db656e",
        "5d0842aaca6e423accdac710dc1d0ce5197c89239b3473c06df79fac2b07b0f5",
        "897349f4218c109e87744a1ee3fca4f2991d1d4ac0b61eb7939787ac5cf63dcf",
        "199e9b54e4d803cb90c7a0630a949cf0ca81cbb7cb2980b30c18ca33f9820cca",
        "7883b7540bb4af84c74f72d6d7d1a8218627b2de807e2de0bfccd5bdbc46f57a",
        "8401099da93c87744923dc8c44b946be723ac936220d43fbbcbe4446beac5979",
        "00d369b1f842d4fc05f4fa294de1b486c57ff836ca8c3f87c890dc9b61156207",
    ),
}
RUNTIME_KEYS = ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version")
STATE_KEYS = ("pos", "quat", "gripper")
CAMERA_KEYS = ("image", "wrist")
DIGEST = re.compile(r"[0-9a-f]{64}")


def require(condition, context, detail):
    if not condition:
        raise ValueError(f"{context}: {detail}")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def expected_jobs():
    suites = (("libero_spatial", range(10), 1000, 280), ("libero_10", (0, 8, 9), 5000, 520))
    return [
        dict(id=f"{suite}_t{task:02d}_i00", suite=suite, task=task, init=0, seed=base + 100 * task, cap=cap)
        for suite, tasks, base, cap in suites
        for task in tasks
    ]


def verify_maps(out):
    index = load_json(out / "map-index.json")
    expected_paths = {f"{pair}/maps/{mode}.json" for pair in SPECS for mode in CONDITIONS[1:]}
    require(set(index) == expected_paths, "map-index.json", "map keys differ from the 22 published conditions")
    for pair, (steps, layers, counts) in SPECS.items():
        files = {path.name for path in (out / pair / "maps").glob("*.json")}
        require(files == {f"{mode}.json" for mode in CONDITIONS[1:]}, pair, "missing or unexpected map files")
        for mode, digest, count in zip(CONDITIONS[1:], PUBLISHED_MAP_DIGESTS[pair], counts, strict=True):
            relative = f"{pair}/maps/{mode}.json"
            data = (out / relative).read_bytes()
            entry = index[relative]
            require(sha256(data) == entry["sha256"] == digest, relative, "published map SHA-256 mismatch")
            obj = json.loads(data)
            cells = obj["plan"]
            require((obj["pair"], str(obj["threshold"]), obj["steps"], obj["layers"]) ==
                    (pair, mode[2:], steps, layers), relative, "wrong map identity")
            require(len(cells) == len({tuple(cell) for cell in cells}) == entry["reused_cells"] == count,
                    relative, "wrong reused cell count or duplicate cell")
            require(all(0 < step < steps and 0 <= layer < layers and branch in ("attn", "mlp")
                        for step, layer, branch in cells), relative, "invalid reuse cell")
    return index


def read_episode(path, pair, condition, job, map_sha):
    row = load_json(path)
    require((row["job"], row["condition"], row["map_sha256"], row["steps"], row["steps_native"])
            == (job, condition, map_sha, SPECS[pair][0], SPECS[pair][0]), path, "incorrect rollout metadata")
    require(type(row["success"]) is bool, path, "invalid success flag")
    length, calls = row["steps_env"], row["calls"]
    require(type(length) is int and 0 < length <= job["cap"], path, "invalid environment horizon")
    require(type(calls) is int and calls == math.ceil(length / 10), path, "invalid rollout call count")
    require(len(row["latency_ms"]) == calls and all(map(positive, row["latency_ms"])), path,
            "invalid rollout diagnostics")
    for key in ("initial_state", "initial_observation", "first_action_sha256", "action_trace_sha256"):
        require(valid_hash(row[key]), path, f"invalid {key}")
    require(isinstance(row["instruction"], str) and row["instruction"].strip(), path, "missing instruction")
    return row


def read_dense_inputs(work, jobs, dense_episodes):
    paths = {path.stem: path for path in (work / "latency_inputs").glob("*.npz")}
    require(set(paths) == {job["id"] for job in jobs}, work, "dense observation keys do not match the 13 tasks")
    manifest = []
    for job in jobs:
        episode_id = job["id"]
        reference = dense_episodes[episode_id]
        path = paths[episode_id]
        with np.load(path, allow_pickle=False) as sample:
            state = [sample[key] for key in STATE_KEYS]
            cameras = [sample[key] for key in CAMERA_KEYS]
            require(all(image.shape == (256, 256, 3) and image.dtype == np.uint8 for image in cameras),
                    path, "invalid RGB camera dimensions or dtype")
            require(tuple(value.shape for value in state) == ((3,), (4,), (2,))
                    and all(np.isfinite(value).all() for value in state), path, "invalid robot state")
            seed = sample["noise_seed"].item()
            prompt = sample["prompt"].item()
        prompt = prompt.decode() if isinstance(prompt, bytes) else str(prompt)
        state_bytes = b"".join(value.tobytes() for value in state)
        digest = sha256(state_bytes + b"".join(image.tobytes() for image in cameras))
        require(type(seed) is int and seed == job["seed"] * 1000, path, "unexpected saved noise seed")
        require(sha256(state_bytes) == reference["initial_state"] and digest == reference["initial_observation"]
                and prompt == reference["instruction"], path, "saved raw input differs from dense rollout")
        manifest.append([episode_id, digest, prompt, seed])
    return sha256(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode())


def timing_samples(path, pair, condition, map_sha, reused, manifest_sha, jobs, runtime):
    obj = load_json(path)
    require((obj["pair"], obj["condition"], obj["map_sha256"], obj["steps"], obj["reused_cells_per_call"])
            == (pair, condition, map_sha, SPECS[pair][0], reused), path, "incorrect timing metadata")
    require(tuple(obj[key] for key in RUNTIME_KEYS) == runtime, path, "runtime or GPU differs")
    require(obj["input_manifest_sha256"] == manifest_sha, path, "raw input manifest differs")
    require((obj["batch_size"], obj["warmups"], obj["n"]) == (1, 3, len(jobs)), path,
            "incorrect batch size, warmups or sample count")
    ids = [sample["episode_id"] for sample in obj["samples"]]
    require(ids == [job["id"] for job in jobs], path, "missing, repeated, unexpected or disordered sample")
    return obj


def percentile(values, quantile):
    ordered = sorted(values)
    rank = quantile * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def verify(out):
    jobs = expected_jobs()
    plan = load_json(out / "plan.json")
    require(set(plan) == set(SPECS), out, "unsupported or missing model")
    for pair in SPECS:
        require(plan[pair]["eval"] == jobs and tuple(plan[pair]["thresholds"]) == THRESHOLDS,
                pair, "task matrix differs from the pinned plan")
    maps = verify_maps(out)
    summary, paired, by_step, mismatches = [], [], [], []
    counts = dict(rollouts=0, e2e_samples=0, action_samples=0)
    runtime_by_model = {}
    for pair, (steps, _, _) in SPECS.items():
        work = out / pair
        locations = (work / "eval", work / "latency", out / "component" / pair)
        for index, directory in enumerate(locations):
            names = ({path.name for path in directory.iterdir() if path.is_dir()}
                     if index == 0 else {path.stem for path in directory.glob("*.json")})
            require(names == set(CONDITIONS), directory, "missing or unexpected conditions")
        for condition in CONDITIONS:
            map_entry = maps.get(f"{pair}/maps/{condition}.json")
            map_sha = map_entry["sha256"] if map_entry else None
            reused = map_entry["reused_cells"] if map_entry else 0
            directory = work / "eval" / condition
            paths = {path.stem: path for path in directory.glob("*.json")}
            require(set(paths) == {job["id"] for job in jobs}, directory, "missing or unexpected rollout keys")
            episodes = {job["id"]: read_episode(paths[job["id"]], pair, condition, job, map_sha) for job in jobs}
            if condition == "dense":
                dense_episodes = episodes
                manifest_sha = read_dense_inputs(work, jobs, dense_episodes)
                runtime = tuple(episodes[jobs[0]["id"]][key] for key in RUNTIME_KEYS)
                require(all(isinstance(value, str) and value and value.lower() != "none" for value in runtime),
                        pair, "missing runtime or hardware fingerprint")
                runtime_by_model[pair] = dict(zip(RUNTIME_KEYS, runtime, strict=True))
            e2e = timing_samples(work / "latency" / f"{condition}.json", pair, condition, map_sha,
                                 reused, manifest_sha, jobs, runtime)
            action = timing_samples(out / "component" / pair / f"{condition}.json", pair, condition, map_sha,
                                    reused, manifest_sha, jobs, runtime)
            require(e2e["warmup_case"] == jobs[0]["id"] and e2e["matmul_precision"] == action["matmul_precision"],
                    directory, "incorrect warmup case or inconsistent precision")
            require(e2e["pi_stock_empty_bitwise_verified"] is (pair == "pi-libero"), directory,
                    "unexpected stock and empty-wrapper equivalence result")
            require(action["verified_matching_action_hashes"] == len(jobs), directory, "action hash audit incomplete")
            if condition == "dense":
                dense_e2e, dense_action = e2e["samples"], action["samples"]
            condition_mismatches = 0
            for job, wall, component, wall_base, component_base in zip(
                jobs, e2e["samples"], action["samples"], dense_e2e, dense_action, strict=True,
            ):
                episode_id = job["id"]
                context = f"{pair}/{condition}/{episode_id}"
                episode, reference = episodes[episode_id], dense_episodes[episode_id]
                require(tuple(episode[key] for key in RUNTIME_KEYS) == runtime, context, "rollout GPU or runtime differs")
                require((episode["initial_state"], episode["instruction"])
                        == (reference["initial_state"], reference["instruction"]), context, "initial state or prompt differs")
                sample_keys = ("suite", "task", "init", "noise_seed", "initial_observation_sha256", "action_sha256")
                require(tuple(wall[key] for key in sample_keys) == tuple(component[key] for key in sample_keys),
                        context, "E2E and action observations, seeds or actions differ")
                require((wall["suite"], wall["task"], wall["init"], wall["noise_seed"], wall["initial_observation_sha256"])
                        == (job["suite"], job["task"], 0, job["seed"] * 1000, reference["initial_observation"]),
                        context, "replay did not consume the expected observation and seed")
                require(valid_hash(wall["action_sha256"]), context, "invalid action hash")
                if episode["initial_observation"] == reference["initial_observation"]:
                    require(wall["action_sha256"] == episode["first_action_sha256"], context,
                            "replay action differs from the matching rollout's first action")
                else:
                    condition_mismatches += 1
                    mismatches.append(dict(pair=pair, condition=condition, episode_id=episode_id,
                                           dense_observation_sha256=reference["initial_observation"],
                                           rollout_observation_sha256=episode["initial_observation"],
                                           initial_state_sha256=reference["initial_state"], instruction=reference["instruction"]))
                wall_ms, action_ms = wall["policy_ms"], component["component_ms"]
                step_ms = component["step_ms"]
                require(positive(wall_ms) and positive(action_ms), context, "nonpositive or nonfinite elapsed time")
                require(len(step_ms) == steps and all(map(positive, step_ms)), context, "invalid CUDA event spans")
                require(math.isclose(sum(step_ms), action_ms, rel_tol=0, abs_tol=1e-6), context,
                        "action total differs from the sum of CUDA event spans")
                paired.append(dict(pair=pair, condition=condition, episode_id=episode_id,
                                   suite=job["suite"], task=job["task"], init=0, seed=job["seed"],
                                   success=int(episode["success"]), env_steps=episode["steps_env"], policy_calls=episode["calls"],
                                   e2e_ms=wall_ms, component_ms=action_ms, e2e_saved_ms=wall_base["policy_ms"] - wall_ms,
                                   component_saved_ms=component_base["component_ms"] - action_ms))
            wall_values = [sample["policy_ms"] for sample in e2e["samples"]]
            action_values = [sample["component_ms"] for sample in action["samples"]]
            wall_p50, wall_p90 = percentile(wall_values, 0.5), percentile(wall_values, 0.9)
            action_p50, action_p90 = percentile(action_values, 0.5), percentile(action_values, 0.9)
            for timing, p50, p90 in ((e2e, wall_p50, wall_p90), (action, action_p50, action_p90)):
                require(math.isclose(timing["median_ms"], p50, abs_tol=1e-6)
                        and math.isclose(timing["p90_ms"], p90, abs_tol=1e-6), directory,
                        "stored timing percentiles differ from raw samples")
            if condition == "dense":
                dense_wall_p50, dense_action_p50 = wall_p50, action_p50
            summary.append(dict(pair=pair, condition=condition, n=len(jobs),
                                success=sum(row["success"] for row in episodes.values()), reused_cells=reused,
                                initial_observation_mismatches=condition_mismatches,
                                e2e_p50_ms=wall_p50, e2e_p90_ms=wall_p90, action_p50_ms=action_p50,
                                action_p90_ms=action_p90, e2e_speedup_vs_dense=dense_wall_p50 / wall_p50,
                                action_speedup_vs_dense=dense_action_p50 / action_p50,
                                e2e_reduction_pct=100 * (1 - wall_p50 / dense_wall_p50),
                                action_reduction_pct=100 * (1 - action_p50 / dense_action_p50)))
            for step in range(steps):
                values = [sample["step_ms"][step] for sample in action["samples"]]
                by_step.append(dict(pair=pair, condition=condition, step=step, n=len(jobs),
                                    p50_ms=percentile(values, 0.5), p90_ms=percentile(values, 0.9)))
            counts["rollouts"] += len(episodes)
            counts["e2e_samples"] += len(e2e["samples"])
            counts["action_samples"] += len(action["samples"])
    hardware = {tuple(runtime[key] for key in RUNTIME_KEYS[:3]) for runtime in runtime_by_model.values()}
    require(len(hardware) == 1, out, "models did not run on the same host and GPU")
    require(tuple(counts.values()) == (312, 312, 312), out, f"incomplete results: {counts}")
    require((len(summary), len(paired), len(by_step)) == (24, 312, 168), out, "unexpected CSV row counts")
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_task_latency.csv", paired)
    write_csv(out / "component_by_step.csv", by_step)
    report = dict(**counts, maps_verified=len(maps), saved_dense_inputs=2 * len(jobs),
                  e2e_warmups_excluded=72, action_warmups_excluded=72, replay_rollouts=0,
                  runtime_by_model=runtime_by_model, initial_observation_mismatches=mismatches)
    path = out / "verification.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = verify(args.out.resolve())
    print(f"Verified rollouts={report['rollouts']}, E2E={report['e2e_samples']}, action={report['action_samples']}, "
          f"maps={report['maps_verified']}, initial RGB mismatches={len(report['initial_observation_mismatches'])}")


if __name__ == "__main__":
    main()
