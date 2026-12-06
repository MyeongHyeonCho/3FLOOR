"""Validate and report the independent success and timing cohorts."""
import argparse
import csv
import math
from pathlib import Path
import re

import numpy as np


PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
RUNTIME_KEYS = ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version")


def read_cohort(runner, directory, condition, jobs, plan_sha, steps, runtime, *, timed):
    intended = {f"{job['id']}.json" for job in jobs}
    actual = {entry.name for entry in directory.glob("*.json")}
    if actual != intended:
        raise ValueError(f"Episode keys differ at {directory}, expected {len(intended)}, found {len(actual)}")
    schedule = runner.EVAL_SCHEDULES["latency" if timed else "success"]
    warmup = {}
    rows = []
    for job in jobs:
        path = directory / f"{job['id']}.json"
        row = runner.read(path)
        identity = (row["job"], row["condition"], row["map_sha256"], row["evaluation_schedule"])
        if identity != (job, condition, plan_sha, schedule):
            raise ValueError(f"Wrong episode identity at {path}")
        if tuple(row[key] for key in RUNTIME_KEYS) != runtime:
            raise ValueError(f"Wrong runtime at {path}")
        if (type(row["success"]) is not bool or row["steps_native"] != steps or row["steps"] != steps
                or type(row["calls"]) is not int or row["calls"] < 1
                or type(row["steps_env"]) is not int or not 0 < row["steps_env"] <= job["cap"]):
            raise ValueError(f"Wrong rollout result at {path}")
        if not all(row[key] for key in ("initial_state", "initial_observation", "instruction")):
            raise ValueError(f"Missing paired input metadata at {path}")
        values = row["latency_ms"]
        if timed:
            session = row["timing_session"]
            if re.fullmatch(r"[0-9a-f]{32}", session) is None:
                raise ValueError(f"Invalid timing session at {path}")
            remaining = warmup.get(session, 3)
            discard = min(remaining, row["calls"])
            warmup[session] = remaining - discard
            if (len(values) != row["calls"] or row["latency_include_from"] != discard
                    or any(not math.isfinite(value) or value <= 0 for value in values)):
                raise ValueError(f"Incorrect timing or process warmup at {path}")
        elif values or row["latency_include_from"] is not None:
            raise ValueError(f"Unexpected timings in success record at {path}")
        rows.append(row)
    return rows


def check_paired(left, right):
    paired = list(zip(left, right, strict=True))
    for first, second in paired:
        if (first["job"], first["initial_state"], first["instruction"]) != (
                second["job"], second["initial_state"], second["instruction"]):
            raise ValueError(f"Paired initial simulator state or instruction differs for {first['job']['id']}")
    return paired


def times_for(rows):
    return [value for row in rows for value in row["latency_ms"][row["latency_include_from"]:]]


def summary_stats(values):
    return {
        "timed_calls": len(values),
        "median_ms": float(np.median(values)) if values else "",
        "p90_ms": float(np.percentile(values, 90)) if values else "",
    }


def table(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def report_split(runner, pair, work, *, success_only=False):
    n, _, thresholds = runner.SPECS[pair]
    manifest = runner.read(work.parent / "plan.json")[pair]
    planned = list(runner.jobs(pair, False))
    timing = [job for job in planned if job["seed"] in runner.LATENCY_SEEDS]
    if (planned, timing, list(thresholds)) != (manifest["eval"], manifest["latency"], manifest["thresholds"]):
        raise ValueError(f"Runner and manifest disagree for {pair}")
    tasks = list(dict.fromkeys(job["task"] for job in planned))
    runtime_record = runner.read(work / "profile/PnPCounterToCab_s100/episode.json")
    runtime = tuple(runtime_record[key] for key in RUNTIME_KEYS)
    summary, by_task = [], []
    for condition in ("dense", *(f"th{value}" for value in thresholds)):
        reuse, sha = runner.static_map(pair, work, condition)
        success = read_cohort(runner, work / "eval" / condition, condition, planned, sha, n, runtime, timed=False)
        if condition == "dense":
            baseline = success
        pairs = check_paired(baseline, success)
        successes = sum(row["success"] for row in success)
        aggregate = dict(condition=condition, episodes=len(success), success=successes,
                         success_pct=100 * successes / len(success),
                         gained=sum(not a["success"] and b["success"] for a, b in pairs),
                         lost=sum(a["success"] and not b["success"] for a, b in pairs),
                         initial_observation_hash_mismatches=sum(
                             a["initial_observation"] != b["initial_observation"] for a, b in pairs),
                         reuse_cells=len(reuse), gpu=runtime_record["gpu"])
        if not success_only:
            measured = read_cohort(runner, work / "latency" / condition, condition, timing, sha, n, runtime, timed=True)
            matching = [row for row in success if row["job"]["seed"] in runner.LATENCY_SEEDS]
            replay = check_paired(matching, measured)
            if condition == "dense":
                dense_measured = measured
            timed_pairs = check_paired(dense_measured, measured)
            aggregate.update(latency_episodes=len(measured),
                             latency_success_mismatches=sum(a["success"] != b["success"] for a, b in replay),
                             latency_observation_hash_mismatches=sum(
                                 a["initial_observation"] != b["initial_observation"] for a, b in replay),
                             latency_paired_observation_hash_mismatches=sum(
                                 a["initial_observation"] != b["initial_observation"] for a, b in timed_pairs),
                             **summary_stats(times_for(measured)))
            median = aggregate["median_ms"]
            if not median:
                raise ValueError(f"No post-warmup timing for {pair}/{condition}")
            aggregate["speedup_vs_dense"] = summary[0]["median_ms"] / median if summary else 1.0
        summary.append(aggregate)
        for task in tasks:
            task_success = [row for row in success if row["job"]["task"] == task]
            task_summary = dict(condition=condition, suite="kitchen24", task=task,
                                episodes=len(task_success), success=sum(row["success"] for row in task_success))
            if not success_only:
                task_replay = [(a, b) for a, b in replay if b["job"]["task"] == task]
                task_timing = [b for _, b in task_replay]
                task_summary.update(latency_episodes=len(task_timing),
                                    latency_success_mismatches=sum(a["success"] != b["success"] for a, b in task_replay),
                                    latency_observation_hash_mismatches=sum(
                                        a["initial_observation"] != b["initial_observation"] for a, b in task_replay),
                                    **summary_stats(times_for(task_timing)))
            by_task.append(task_summary)
    prefix = "success_" if success_only else ""
    table(work / f"{prefix}summary.csv", summary)
    table(work / f"{prefix}by_task.csv", by_task)
    print(pair, sum(row["episodes"] for row in summary), "success episodes",
          sum(row.get("latency_episodes", 0) for row in summary), "timed episodes", flush=True)


if __name__ == "__main__":
    import runner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--success-only", action="store_true")
    options = parser.parse_args()
    for pair in PAIRS:
        report_split(runner, pair, options.out / pair, success_only=options.success_only)
