"""Audit Thor clock settings and align sampled frequencies with replay calls."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median


PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
STAGES = ("plain", "profiled")
TEMPERATURE = re.compile(r"\b([\w-]+)@(-?\d+(?:\.\d+)?)C")


def read_json(path):
    return json.loads(path.read_text())


def read_telemetry(path, domains):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or ()) != {"started_ns", "stopped_ns", *domains}:
            raise ValueError(f"Unexpected clock columns in {path}")
        rows = [{name: int(value) for name, value in row.items()} for row in reader]
    previous_stop = 0
    for row in rows:
        start, stop = row["started_ns"], row["stopped_ns"]
        if start < previous_stop or stop <= start:
            raise ValueError(f"Overlapping or invalid monotonic clock windows in {path}")
        if any(row[domain] < 0 for domain in domains):
            raise ValueError(f"Negative frequency in {path}")
        previous_stop = stop
    return rows


def thermal_log(path):
    samples = defaultdict(list)
    line_count = 0
    if not path.is_file():
        return None
    with path.open() as stream:
        for line in stream:
            line_count += 1
            for sensor, temp in TEMPERATURE.findall(line):
                samples[sensor].append(float(temp))
    return {
        "lines": line_count,
        "alignment": "Whole log only. Tegrastats uses wall time, and replay uses monotonic time.",
        "temperature_c": {sensor: {"count": len(temps), "min": min(temps),
                                   "median": median(temps), "max": max(temps)}
                          for sensor, temps in sorted(samples.items())},
    }


def read_calls(run, limits_start):
    calls = []
    coverage = {}
    for pair in PAIRS:
        metadata_path = run / pair / "metadata.json"
        if not metadata_path.is_file():
            coverage[pair] = {"present": False}
            continue
        metadata = read_json(metadata_path)
        if metadata["pair"] != pair or metadata["clock_limits"] != limits_start:
            raise ValueError(f"Clock limits or pair changed in {metadata_path}")
        n_expected = metadata["jobs"] * len(metadata["map_sha256"])
        repeats = metadata["repeats"]
        status = coverage[pair] = {"present": True, "jobs": metadata["jobs"],
                                   "conditions": len(metadata["map_sha256"]),
                                   "repeats_expected_per_stage": repeats, "stages": {}}
        for stage in STAGES:
            files = sorted((run / pair / stage).glob("repeat-*.json"))
            seen = set()
            for path in files:
                sweep = read_json(path)
                repeat = sweep["repeat"]
                if (sweep["run"] != metadata or sweep["stage"] != stage
                        or repeat in seen or not 1 <= repeat <= repeats
                        or len(sweep["samples"]) != n_expected):
                    raise ValueError(f"Unexpected or incomplete sweep at {path}")
                seen.add(repeat)
                keys = set()
                for sample in sweep["samples"]:
                    key = (sample["condition"], sample["episode_id"])
                    start, stop = sample["started_ns"], sample["stopped_ns"]
                    if key in keys or key[0] not in metadata["map_sha256"] or not 0 < start < stop:
                        raise ValueError(f"Invalid call in {path}: {key}")
                    keys.add(key)
                    calls.append((pair, stage, repeat, *key, start, stop))
            status["stages"][stage] = {"repeats_present": sorted(seen), "calls": len(seen) * n_expected}
    calls.sort(key=lambda row: row[-2])
    if any(first[-1] > second[-2] for first, second in zip(calls, calls[1:])):
        raise ValueError("Measured call windows overlap or monotonic timestamps span different boots")
    return calls, coverage


def new_bucket():
    return Counter(), set(), set()


def align(calls, telemetry, domains, targets):
    starts = [row["started_ns"] for row in telemetry]
    stops = [row["stopped_ns"] for row in telemetry]
    off_target = [{domain for domain in domains if row[domain] != targets[domain]}
                  for row in telemetry]
    buckets = defaultdict(new_bucket)
    coverage_rows = []
    for pair, stage, repeat, condition, episode, start, stop in calls:
        first = bisect_right(stops, start)
        last = bisect_left(starts, stop)
        overlap = range(first, last)
        contained = [index for index in overlap if start <= starts[index] and stops[index] <= stop]
        between = first > 0 and last < len(telemetry) and not overlap
        inside_domain_changes = set().union(*(off_target[i] for i in contained))
        overlap_domain_changes = set().union(*(off_target[i] for i in overlap))
        for key in (("all",), (pair,), (pair, stage), (pair, stage, f"repeat-{repeat:02d}"),
                    (pair, stage, condition)):
            counter, overlap_indices, inside_indices = buckets[key]
            counter.update({"calls": 1, "calls_with_overlap": bool(overlap),
                            "calls_with_fully_contained_row": bool(contained),
                            "calls_bracketed_without_overlap": between,
                            "calls_with_off_target_in_contained_row": bool(inside_domain_changes),
                            "calls_with_off_target_in_overlapping_row": bool(overlap_domain_changes)})
            overlap_indices.update(overlap)
            inside_indices.update(contained)
        coverage_rows.append(dict(
            pair=pair, stage=stage, repeat=repeat, condition=condition, episode_id=episode,
            started_ns=start, stopped_ns=stop, overlapping_clock_rows=len(overlap),
            fully_contained_clock_rows=len(contained), bracketed_without_overlap=between,
            contained_off_target_domains="+".join(sorted(inside_domain_changes)),
            overlapping_off_target_domains="+".join(sorted(overlap_domain_changes)),
        ))
    return buckets, coverage_rows


def frequencies(rows, domains, targets):
    result = {}
    for domain in domains:
        counts = Counter(row[domain] for row in rows)
        target = targets[domain]
        count = sum(counts.values())
        result[domain] = {
            "samples": count,
            "target": target,
            "observed_min": min(counts, default=None),
            "observed_max": max(counts, default=None),
            "observed_histogram": dict(sorted(counts.items())),
            "observed_at_target": counts[target],
            "observed_off_target": count - counts[target],
            "observed_below_target": sum(n for value, n in counts.items() if value < target),
            "observed_above_target": sum(n for value, n in counts.items() if value > target),
        }
    return result


def summarize(buckets, telemetry, domains, targets):
    summary = {}
    for key, (counter, overlap, contained) in sorted(buckets.items()):
        n = counter["calls"]
        summary["/".join(key)] = {
            **counter,
            "calls_without_overlap": n - counter["calls_with_overlap"],
            "overlap_coverage_fraction": counter["calls_with_overlap"] / n,
            "full_row_coverage_fraction": counter["calls_with_fully_contained_row"] / n,
            "clock_rows_overlapping_calls": len(overlap),
            "clock_rows_fully_contained_in_calls": len(contained),
            "frequency_in_overlapping_rows": frequencies([telemetry[i] for i in overlap], domains, targets),
            "frequency_in_fully_contained_rows": frequencies([telemetry[i] for i in contained], domains, targets),
        }
    return summary


def interval_stats(ns_values):
    return dict(min_ms=min(ns_values) / 1e6, median_ms=median(ns_values) / 1e6,
                max_ms=max(ns_values) / 1e6) if ns_values else None


def main(run):
    logs = run / "logs"
    limits_start = read_json(logs / "clock-limits-start.json")
    end_file = logs / "clock-limits-end.json"
    limits_end = read_json(end_file) if end_file.is_file() and end_file.stat().st_size else None
    domains = tuple(limits_start)
    targets = {name: limits["max"] for name, limits in limits_start.items()}
    if (not {"gpc_hz", "emc_hz"}.issubset(domains) or not any(d.endswith("_khz") for d in domains)
            or any(v <= 0 or limits_start[k]["min"] != v for k, v in targets.items())):
        raise ValueError("Start settings do not show fixed GPC, EMC and CPU clock limits")
    telemetry = read_telemetry(logs / "clocks.csv", domains)
    calls, coverage = read_calls(run, limits_start)
    buckets, call_rows = align(calls, telemetry, domains, targets)
    summary = summarize(buckets, telemetry, domains, targets)
    complete = all(status["present"]
                   and all(len(stage["repeats_present"]) == status["repeats_expected_per_stage"]
                           for stage in status["stages"].values()) for status in coverage.values())
    report = {
        "call_alignment": {
            "overlap": "Clock row's sysfs read window has positive time overlap with the call.",
            "fully_contained": "Entire clock row's sysfs read window lies inside the timed call.",
            "bracketed_without_overlap": "At least one clock row before and after the call, with no overlap.",
            "limitation": "Periodic samples constrain observed frequencies, not continuous within-call frequency.",
        },
        "clock_limits_at_start": limits_start,
        "clock_limits_at_end": limits_end,
        "end_limits_match_start": limits_end == limits_start if limits_end is not None else None,
        "replay_complete": complete,
        "replay_sweeps": coverage,
        "telemetry_rows": len(telemetry),
        "telemetry_read_window": interval_stats([
            row["stopped_ns"] - row["started_ns"] for row in telemetry]),
        "telemetry_sampling_interval": interval_stats([
            after["started_ns"] - before["started_ns"] for before, after in zip(telemetry, telemetry[1:])]),
        "all_telemetry_frequency": frequencies(telemetry, domains, targets),
        "timed_call_groups": summary,
        "thermal": thermal_log(logs / "tegrastats.log"),
    }
    destination = run / "clock-verification.json"
    temp = destination.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(destination)
    if call_rows:
        destination = run / "clock-coverage-by-call.csv"
        temp = destination.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(call_rows[0]))
            writer.writeheader()
            writer.writerows(call_rows)
        temp.replace(destination)
    overall = summary.get("all")
    print(f"{len(telemetry)} clock rows, {len(calls)} calls; complete replay: {complete}")
    if overall:
        print(f"{overall['calls_with_overlap']} calls with a clock row overlap, "
              f"{overall['calls_with_fully_contained_row']} with fully contained rows, "
              f"{overall['calls_with_off_target_in_contained_row']} off-target in fully contained rows")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = main(args.run)
    if args.require_complete and not (report["replay_complete"] and report["end_limits_match_start"]):
        parser.exit(1, "Replay is incomplete or end clock limits differ from start.\n")
