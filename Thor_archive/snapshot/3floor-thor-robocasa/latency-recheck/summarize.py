"""Validate and summarize the full fixed-clock RoboCasa24 latency recheck."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import median


MODELS = {"gr00t-robocasa": (10, 4), "xiaomi-robocasa": (12, 5)}
STAGES = ("plain", "profiled")
TASKS = 24
REPEATS = 3
WARMUPS = 3
METRICS = ("e2e_ms", "profiled_e2e_ms", "vlm_ms", "dit_ms", "profiled_remainder_ms")
HASH_FIELDS = ("noise_seed", "action_sha256", "snapshot_sha256")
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
    """Linear interpolation, like the published RoboCasa24 percentiles."""
    values = sorted(values)
    position = p * (len(values) - 1)
    left = int(position)
    right = min(left + 1, len(values) - 1)
    return values[left] + (position - left) * (values[right] - values[left])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def references(source, pair, meta, spec, maps, modes, jobs, steps):
    work = source / pair
    files = work / "latency_inputs"
    manifest = read(files / "manifest.json")
    manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(set(manifest) == set(jobs) and manifest_sha == meta["input_manifest_sha256"],
            f"{pair}: Dense input manifest differs from metadata or source plan")
    for job in jobs:
        require(sha(files / f"{job}.npz") == manifest[job]["snapshot_sha256"], f"{pair}/{job}: bad saved input")
    originals = {}
    for mode in modes:
        path = work / "latency" / f"{mode}.json"
        reference = read(path)
        if mode == "dense":
            digest, count = None, 0
        else:
            index_key = f"{pair}/maps/{mode}.json"
            digest = sha(source / index_key)
            entry = maps[index_key]
            count = entry["reuse_cells"]
            require(digest == entry["sha256"], f"{pair}/{mode}: verified source map SHA-256 has changed")
        require(reference["map_sha256"] == meta["map_sha256"][mode] == digest
                and reference["reused_cells"] == meta["reused_cells"][mode] == count
                and reference["input_manifest_sha256"] == manifest_sha
                and reference["device"] == meta["device"] and reference["steps"] == steps,
                f"{pair}/{mode}: reference provenance differs")
        samples = reference["samples"]
        by_job = {row["episode_id"]: row for row in samples}
        require(len(samples) == TASKS and set(by_job) == set(jobs), f"{pair}/{mode}: incomplete source replay keys")
        for job, row in by_job.items():
            require(all(row[k] == v for k, v in manifest[job].items()),
                    f"{pair}/{mode}/{job}: reference observation differs from Dense manifest")
            originals[job, mode] = tuple(row[k] for k in HASH_FIELDS)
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
            require(tuple(row[k] for k in HASH_FIELDS) == originals[job, mode],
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
    source_spec = read(source / "plan.json")
    maps = read(source / "map-index.json")
    clocks = clock_limits(out)
    with (source / "summary.csv").open(newline="") as stream:
        old = {(row["pair"], row["condition"]): row for row in csv.DictReader(stream)}
    rng = Random(BOOTSTRAP_SEED)
    bootstrap = [rng.choices(range(TASKS), k=TASKS) for _ in range(BOOTSTRAP_DRAWS)]
    summary, step_rows, contrasts, task_details = [], [], [], []
    verified, counts = {}, Counter()
    host_identity = None
    for pair, (n_modes, steps) in MODELS.items():
        spec = source_spec[pair]
        modes = ("dense", *(f"th{threshold}" for threshold in spec["thresholds"]))
        jobs = [job["id"] for job in spec["eval"]]
        meta = read(out / pair / "metadata.json")
        require(meta["pair"] == pair and meta["source_run"] == source.name
                and meta["jobs"] == len(set(jobs)) == len(jobs) == TASKS and meta["steps"] == steps
                and meta["repeats"] == REPEATS and meta["batch_size"] == 1
                and meta["warmups_per_mode_per_pass"] == WARMUPS and meta["clock_limits"] == clocks
                and len(modes) == len(set(modes)) == n_modes and set(modes) == set(meta["map_sha256"])
                and set(modes) == set(meta["reused_cells"]) and meta["device"] == read(source / pair / "device.json"),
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
        originals = references(source, pair, meta, spec, maps, modes, jobs, steps)
        plain, plain_orders = stage_records(out, pair, "plain", meta, modes, jobs, steps, originals)
        profile, profile_orders = stage_records(out, pair, "profiled", meta, modes, jobs, steps, originals)
        require(plain.keys() == profile.keys() and plain_orders == profile_orders,
                f"{pair}: clean and instrumented schedules differ")
        local = summarize_model(pair, modes, jobs, meta, old, plain, profile, bootstrap)
        for target, rows in zip((summary, step_rows, contrasts, task_details), local, strict=True):
            target.extend(rows)
        counts.update(plain=len(plain), profiled=len(profile))
        verified[pair] = dict(condition_count=n_modes, tasks=TASKS, repeats=REPEATS, plain=len(plain),
                              profiled=len(profile), original_hash_matched=len(plain) + len(profile))
    require(counts == {"plain": 1584, "profiled": 1584}, f"Wrong sample count: {counts}")
    write_csv(out / "summary.csv", summary)
    write_csv(out / "component_by_step.csv", step_rows)
    write_csv(out / "paired_adjacent_thresholds.csv", contrasts)
    write_csv(out / "paired_adjacent_by_task.csv", task_details)
    report = dict(
        source_run=source.name, counts=dict(counts), models=verified, fixed_clock_setpoints=clocks,
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="task",
                       estimator="Median of 24 within-task medians of three paired repeat deltas"),
        timing=dict(e2e="Uninstrumented CUDA-synchronized policy wall time",
                    vlm="Backbone forward CUDA interval within the instrumented E2E call",
                    dit="Sum of native DiT forward CUDA intervals within that same instrumented E2E call",
                    profiled_remainder="Instrumented E2E wall time minus same-call VLM and DiT intervals"),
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
