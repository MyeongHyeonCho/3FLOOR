"""Validate and summarize the fixed-clock Thor LIBERO latency recheck."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import median


MODELS = {"pi-libero": (10, 18), "gr00t-libero": (4, 32)}
STAGES = ("plain", "profiled")
TASKS = 13
REPEATS = 3
WARMUPS = 3
MODES = ("dense", *(f"th{value / 100:.2f}" for value in range(98, 77, -2)))
METRICS = ("e2e_ms", "profiled_e2e_ms", "vlm_ms", "dit_ms", "profiled_remainder_ms")
REPLAY_FIELDS = ("noise_seed", "action_sha256", "initial_observation_sha256")
RUNTIME_KEYS = ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version")
BOOTSTRAP_SEED = 20261206
BOOTSTRAP_DRAWS = 5000


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def quantile(values, p):
    """Use the same linear interpolation as the prior Thor evaluations."""
    values = sorted(values)
    position = p * (len(values) - 1)
    left = int(position)
    right = min(left + 1, len(values) - 1)
    return values[left] + (position - left) * (values[right] - values[left])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_path(source, relative, hashes):
    path = source / relative
    require(sha(path) == hashes[relative], f"{relative}: differs from the original run checksum")
    return path


def clock_limits(out):
    """Validate the setpoints; sampled effective clocks are audited separately."""
    start = read(out / "logs" / "clock-limits-start.json")
    end = read(out / "logs" / "clock-limits-end.json")
    require(start == end, "Requested Thor clocks changed from start to end")
    require({"gpc_hz", "emc_hz"} <= set(start) and any(name.endswith("_khz") for name in start),
            "GPU, EMC, and CPU clock limits are required")
    require(all(bounds["min"] == bounds["max"] and bounds["min"] > 0 for bounds in start.values()),
            "GPU, EMC, and CPU limits must be fixed")
    return start


def references(source, pair, meta, maps, jobs, steps, layers, input_hashes, source_hashes):
    # The original LIBERO verifier bound each exact NPZ checksum to a verified
    # Dense episode and to the ordered observation/prompt/seed manifest.
    dense = {}
    input_manifest = []
    for job in jobs:
        key = job["id"]
        snapshot = f"{pair}/latency_inputs/{key}.npz"
        verified_path(source, snapshot, input_hashes)
        episode = read(verified_path(source, f"{pair}/eval/dense/{key}.json", input_hashes))
        require(episode["job"] == job, f"{pair}/{key}: original Dense rollout does not match the plan")
        dense[key] = (job["seed"] * 1000, episode["initial_observation"], input_hashes[snapshot])
        input_manifest.append([key, episode["initial_observation"], episode["instruction"], job["seed"] * 1000])
    manifest_sha = hashlib.sha256(
        json.dumps(input_manifest, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    require(manifest_sha == meta["input_manifest_sha256"]
            and meta["snapshot_sha256"] == {key: values[2] for key, values in dense.items()},
            f"{pair}: original LIBERO input manifest differs")
    originals = {}
    for mode in MODES:
        if mode == "dense":
            digest, count = None, 0
        else:
            index_key = f"{pair}/maps/{mode}.json"
            entry = maps[index_key]
            digest, count = entry["sha256"], entry["reused_cells"]
            obj = read(verified_path(source, index_key, source_hashes))
            require(source_hashes[index_key] == digest
                    and (obj["pair"], str(obj["threshold"]), obj["steps"], obj["layers"])
                    == (pair, mode[2:], steps, layers)
                    and len({tuple(cell) for cell in obj["plan"]}) == len(obj["plan"]) == count
                    and all(0 < step < steps and 0 <= layer < layers and branch in ("attn", "mlp")
                            for step, layer, branch in obj["plan"]),
                    f"{pair}/{mode}: verified source map identity, shape or cells differ")
        require(meta["map_sha256"][mode] == digest and meta["reused_cells"][mode] == count,
                f"{pair}/{mode}: recheck map provenance differs")
        raw_paths = (f"{pair}/latency/{mode}.json", f"component/{pair}/{mode}.json")
        compared = []
        for relative in raw_paths:
            ref = read(verified_path(source, relative, input_hashes))
            require((ref["pair"], ref["condition"], ref["map_sha256"], ref["reused_cells_per_call"], ref["steps"],
                     ref["batch_size"], ref["warmups"], ref["n"], ref["input_manifest_sha256"])
                    == (pair, mode, digest, count, steps, 1, WARMUPS, TASKS, manifest_sha)
                    and all(ref[key] == meta["device"][key] for key in (*RUNTIME_KEYS, "matmul_precision")),
                    f"{relative}: original timing provenance differs")
            samples = ref["samples"]
            require([row["episode_id"] for row in samples] == [job["id"] for job in jobs],
                    f"{relative}: original replay keys differ")
            compared.append(samples)
        for job, e2e, component in zip(jobs, *compared, strict=True):
            key = job["id"]
            seed, observation, digest = dense[key]
            canonical = (e2e["noise_seed"], e2e["action_sha256"], e2e["initial_observation_sha256"])
            require(tuple(component[k] for k in REPLAY_FIELDS) == canonical
                    and (e2e["noise_seed"], e2e["initial_observation_sha256"]) == (seed, observation)
                    and (e2e["suite"], e2e["task"], e2e["init"]) == (job["suite"], job["task"], 0),
                    f"{pair}/{mode}/{key}: original E2E or Action replay differs from Dense manifest")
            originals[key, mode] = (*canonical, digest)
    return originals


def stage_records(out, pair, stage, meta, modes, jobs, steps, originals):
    directory = out / pair / stage
    names = [f"repeat-{n:02d}.json" for n in range(1, REPEATS + 1)]
    require({p.name for p in directory.glob("repeat-*.json")} == set(names),
            f"{pair}/{stage}: expected three completed sweep files")
    data, orders = {}, []
    positions = Counter()
    expected_keys = {(job, mode) for job in jobs for mode in modes}
    previous_end = 0
    for repeat, name in enumerate(names, 1):
        path = directory / name
        doc = read(path)
        require(doc["run"] == meta and doc["stage"] == stage and doc["repeat"] == repeat,
                f"{path}: sweep metadata differs from run")
        rows = doc["samples"]
        require(len(rows) == len(expected_keys) and {(r["episode_id"], r["condition"]) for r in rows} == expected_keys,
                f"{path}: incomplete or duplicate episode/condition keys")
        order = []
        for pos, row in enumerate(rows):
            job, mode = row["episode_id"], row["condition"]
            order.append((job, mode))
            order_position, condition_position = divmod(pos, len(modes))
            require((row["order_position"], row["condition_position"]) == (order_position, condition_position)
                    and rows[order_position * len(modes)]["episode_id"] == job,
                    f"{path}: noncontiguous task block or inconsistent slot")
            positions[mode, condition_position] += 1
            require(tuple(row[k] for k in (*REPLAY_FIELDS, "snapshot_sha256")) == originals[job, mode],
                    f"{path}/{job}/{mode}: action, seed, or saved observation SHA differs")
            start, end = row["started_ns"], row["stopped_ns"]
            require(type(start) is int and type(end) is int and previous_end < start < end
                    and isclose(row["e2e_ms"], (end - start) / 1e6, rel_tol=1e-12),
                    f"{path}/{job}/{mode}: invalid elapsed time or interval order")
            previous_end = end
            fields = {"vlm_ms", "dit_ms", "dit_step_ms"}
            if stage == "plain":
                require(not fields.intersection(row), f"{path}: uninstrumented pass has profiler fields")
            else:
                times = row["dit_step_ms"]
                require(len(times) == steps and all(isfinite(v) and v > 0 for v in [row["vlm_ms"], *times])
                        and isclose(row["dit_ms"], sum(times), rel_tol=1e-12)
                        and row["e2e_ms"] + 0.001 >= row["vlm_ms"] + row["dit_ms"],
                        f"{path}/{job}/{mode}: invalid CUDA intervals or measured steps")
            data[repeat, job, mode] = row
        orders.append(order)
    require(len(positions) == len(modes) ** 2 and max(positions.values()) - min(positions.values()) <= 1,
            f"{pair}/{stage}: ordered condition slots are not balanced")
    return data, orders


def fields_for(plain, profile):
    return {
        "e2e_ms": plain["e2e_ms"],
        "profiled_e2e_ms": profile["e2e_ms"],
        "vlm_ms": profile["vlm_ms"],
        "dit_ms": profile["dit_ms"],
        "profiled_remainder_ms": profile["e2e_ms"] - profile["vlm_ms"] - profile["dit_ms"],
    }


def summarize_model(pair, modes, jobs, meta, old, plain, profile, bootstrap):
    repeats = range(1, REPEATS + 1)
    data = {key: fields_for(plain[key], profile[key]) for key in plain}
    summary, steps, contrasts, task_details = [], [], [], []
    dense_e2e = median([m["e2e_ms"] for (_, _, mode), m in data.items() if mode == "dense"])
    dense_dit = median([m["dit_ms"] for (_, _, mode), m in data.items() if mode == "dense"])
    for mode in modes:
        keys = [(repeat, job, mode) for repeat in repeats for job in jobs]
        row = dict(pair=pair, condition=mode, n_tasks=len(jobs), repeats=REPEATS, n_samples=len(keys),
                   reused_cells=meta["reused_cells"][mode], baseline_success=old[pair, mode]["success"],
                   map_sha256=meta["map_sha256"][mode])
        for metric in METRICS:
            prefix = metric.removesuffix("_ms")
            values = [data[key][metric] for key in keys]
            row[f"{prefix}_p50_ms"] = median(values)
            row[f"{prefix}_p90_ms"] = quantile(values, 0.90)
        row["e2e_speedup_vs_dense"] = dense_e2e / row["e2e_p50_ms"]
        row["dit_speedup_vs_dense"] = dense_dit / row["dit_p50_ms"]
        row["source_formal_e2e_p50_ms"] = old[pair, mode]["e2e_p50_ms"]
        row["source_formal_e2e_speedup_vs_dense"] = old[pair, mode]["e2e_speedup_vs_dense"]
        summary.append(row)
        for step in range(meta["steps"]):
            values = [profile[key]["dit_step_ms"][step] for key in keys]
            steps.append(dict(pair=pair, condition=mode, step=step, n_samples=len(keys),
                              p50_ms=median(values), p90_ms=quantile(values, 0.90)))
    for first, second in zip(modes[1:], modes[2:]):
        for metric in METRICS:
            differences = []
            for job in jobs:
                values = [data[repeat, job, second][metric] - data[repeat, job, first][metric] for repeat in repeats]
                middle = median(values)
                differences.append(middle)
                task_details.append(dict(pair=pair, from_condition=first, to_condition=second, metric=metric,
                                         episode_id=job, repeat_1_delta_ms=values[0], repeat_2_delta_ms=values[1],
                                         repeat_3_delta_ms=values[2], paired_median_delta_ms=middle))
            boot = [median([differences[index] for index in indices]) for indices in bootstrap]
            contrasts.append(dict(pair=pair, from_condition=first, to_condition=second, metric=metric,
                                  n_tasks=len(jobs), n_repeats=REPEATS, paired_median_delta_ms=median(differences),
                                  cluster_bootstrap_ci95_low_ms=quantile(boot, 0.025),
                                  cluster_bootstrap_ci95_high_ms=quantile(boot, 0.975),
                                  faster_tasks=sum(value < 0 for value in differences),
                                  slower_tasks=sum(value > 0 for value in differences),
                                  tied_tasks=sum(value == 0 for value in differences)))
    return summary, steps, contrasts, task_details


def summarize(out):
    source = Path((out / "source-run.txt").read_text().strip())
    provenance = source / "provenance"
    input_hashes, source_hashes = [
        {name: digest for digest, name in (line.split("  ", 1) for line in path.read_text().splitlines())}
        for path in (provenance / "result-files.sha256", provenance / "source-files.sha256")
    ]
    source_spec = read(verified_path(source, "plan.json", source_hashes))
    maps = read(verified_path(source, "map-index.json", source_hashes))
    require(set(source_spec) == set(MODELS) and len(maps) == 22, "Original plan or map index differs")
    verified_original = read(verified_path(source, "verification.json", input_hashes))
    require(all(verified_original[key] == count for key, count in
                {"rollouts": 312, "e2e_samples": 312, "action_samples": 312,
                 "saved_dense_inputs": 26, "maps_verified": 22}.items()), "Original run is not fully verified")
    clocks = clock_limits(out)
    with verified_path(source, "summary.csv", input_hashes).open(newline="") as stream:
        old = {(row["pair"], row["condition"]): row for row in csv.DictReader(stream)}
    rng = Random(BOOTSTRAP_SEED)
    bootstrap = [rng.choices(range(TASKS), k=TASKS) for _ in range(BOOTSTRAP_DRAWS)]
    summary, step_rows, contrasts, task_details = [], [], [], []
    verified, counts = {}, Counter()
    host_identity = None
    for pair, (steps, layers) in MODELS.items():
        spec = source_spec[pair]
        modes = ("dense", *(f"th{threshold}" for threshold in spec["thresholds"]))
        jobs = spec["eval"]
        keys = [job["id"] for job in jobs]
        n_modes = len(MODES)
        meta = read(out / pair / "metadata.json")
        require(meta["pair"] == pair and meta["source_run"] == source.name
                and meta["jobs"] == len(set(keys)) == len(jobs) == TASKS and meta["steps"] == steps
                and meta["repeats"] == REPEATS and meta["batch_size"] == 1
                and meta["warmups_per_mode_per_pass"] == WARMUPS and meta["clock_limits"] == clocks
                and modes == MODES and set(modes) == set(meta["map_sha256"]) == set(meta["reused_cells"])
                and all(meta["device"][key] == verified_original["runtime_by_model"][pair][key] for key in RUNTIME_KEYS),
                f"{pair}: run metadata differs from required fixed-input protocol")
        identity = (
            meta["device"]["gpu_uuid"], meta["device"]["hostname"],
            meta["power_mode"], meta["order_seed"], meta["code_sha256"],
        )
        if host_identity is None:
            host_identity = identity
            for filename, digest in meta["code_sha256"].items():
                require(sha(out / "code" / filename) == digest, f"Run source altered: {filename}")
        require(host_identity == identity, "Host, power mode, or replay code differs across models")
        originals = references(source, pair, meta, maps, jobs, steps, layers, input_hashes, source_hashes)
        plain, plain_orders = stage_records(out, pair, "plain", meta, modes, keys, steps, originals)
        profile, profile_orders = stage_records(out, pair, "profiled", meta, modes, keys, steps, originals)
        require(plain.keys() == profile.keys() and plain_orders == profile_orders,
                f"{pair}: clean and instrumented schedules differ")
        local = summarize_model(pair, modes, keys, meta, old, plain, profile, bootstrap)
        for target, rows in zip((summary, step_rows, contrasts, task_details), local, strict=True):
            target.extend(rows)
        counts.update(plain=len(plain), profiled=len(profile))
        verified[pair] = dict(condition_count=n_modes, tasks=TASKS, repeats=REPEATS, plain=len(plain),
                              profiled=len(profile), original_hash_matched=len(plain) + len(profile))
    expected_calls = len(MODELS) * len(MODES) * TASKS * REPEATS
    require(counts == dict.fromkeys(STAGES, expected_calls), f"Wrong sample count: {counts}")
    write_csv(out / "summary.csv", summary)
    write_csv(out / "component_by_step.csv", step_rows)
    write_csv(out / "paired_adjacent_thresholds.csv", contrasts)
    write_csv(out / "paired_adjacent_by_task.csv", task_details)
    report = dict(
        source_run=source.name, counts=dict(counts), models=verified, fixed_clock_setpoints=clocks,
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="task",
                       estimator=f"Median of {TASKS} within-task medians of three paired repeat deltas"),
        timing=dict(e2e="Uninstrumented CUDA-synchronized policy wall time",
                    vlm="Same-call CUDA prefix (pi-libero) or backbone (gr00t-libero) interval",
                    dit="Same-call sum of native Gemma expert (pi-libero) or action DiT (gr00t-libero) intervals",
                    profiled_remainder="Instrumented E2E wall time minus same-call VLM and Action intervals"),
        direction="Lower threshold minus previous higher threshold in milliseconds. Negative means faster.",
    )
    tmp = out / "verification-latency.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out / "verification-latency.json")
    print(f"Verified {counts['plain']} clean and {counts['profiled']} instrumented calls against original input, seed, and action hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fixed-clock run root")
    summarize(parser.parse_args().out)
