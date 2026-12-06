"""Normalize verified RTX 5090 and Jetson Thor LIBERO success data from Git."""

import argparse
import csv
import io
import subprocess
from pathlib import Path


PAIRS = ("pi-libero", "gr00t-libero")
CONDITIONS = ("dense", *(f"th{value / 100:.2f}" for value in range(98, 77, -2)))
PRIMARY = "Threshold_based/5090/additional_th084_th078"
THOR = "Threshold_based/5090/thor_latency_libero/summary"
AGGREGATE_COLUMNS = ("condition", "successes", "episodes", "gained", "lost")
TASK_COLUMNS = ("condition", "task_id", "task_label", "successes", "episodes")
TASK_KEYS = {
    "libero_spatial": tuple(range(10)),
    "libero_10": (0, 8, 9),
}
SUITE_NAMES = {"libero_spatial": "Spatial", "libero_10": "LIBERO-10"}


def git_rows(repo, ref, path):
    data = subprocess.check_output(["git", "-C", str(repo), "show", f"{ref}:{path}"])
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def write(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key):
    result = {}
    for row in rows:
        value = key(row)
        if value in result:
            raise ValueError(f"Duplicate row for {value}")
        result[value] = row
    return result


def normalize(repo, ref, out):
    primary = index(git_rows(repo, ref, f"{PRIMARY}/summary.csv"),
                    lambda r: (r["pair"], r["condition"]))
    tasks = index(git_rows(repo, ref, f"{PRIMARY}/by_task.csv"),
                  lambda r: (r["pair"], r["condition"], r["suite"], int(r["task"])))
    pairs = index((r for r in git_rows(repo, ref, f"{PRIMARY}/paired_success.csv")
                   if r["reference"] == "dense"),
                  lambda r: (r["pair"], r["target"]))
    thor = index(git_rows(repo, ref, f"{THOR}/summary.csv"),
                 lambda r: (r["pair"], r["condition"]))
    thor_tasks = index(git_rows(repo, ref, f"{THOR}/paired_task_latency.csv"),
                       lambda r: (r["pair"], r["condition"], r["suite"], int(r["task"])))
    if len(primary) != 24 or len(tasks) != 312 or len(pairs) != 22 or len(thor) != 24 or len(thor_tasks) != 312:
        raise ValueError("Incomplete source cohorts")

    task_keys = [(suite, task) for suite, group in TASK_KEYS.items() for task in group]
    for pair in PAIRS:
        primary_rows, task_rows, thor_rows = [], [], []
        baseline = int(primary[pair, "dense"]["success"])
        for mode in CONDITIONS:
            row = primary[pair, mode]
            gained, lost = int(row["gained"]), int(row["lost"])
            n, success = int(row["episodes"]), int(row["success"])
            if n != 130 or success != baseline + gained - lost:
                raise ValueError(f"Unpaired or unexpected 5090 success for {pair}/{mode}")
            if mode == "dense" and (gained or lost):
                raise ValueError(f"Dense baseline changed for {pair}")
            if mode != "dense":
                d = pairs[pair, mode]
                joined = tuple(int(d[field]) for field in ("n", "both_succeeded", "both_failed", "gained", "lost"))
                if joined != (n, baseline - lost, n - baseline - gained, gained, lost):
                    raise ValueError(f"5090 Dense pairing mismatch for {pair}/{mode}")
            primary_rows.append(dict(condition=mode, successes=success, episodes=n, gained=gained, lost=lost))

            subgroup = []
            for suite, task in task_keys:
                src = tasks[pair, mode, suite, task]
                if int(src["episodes"]) != 10:
                    raise ValueError(f"Unexpected 5090 task cohort for {pair}/{mode}/{suite}/{task}")
                subgroup.append(dict(condition=mode, task_id=f"{suite}:{task}",
                                     task_label=f"{SUITE_NAMES[suite]} {task}",
                                     successes=int(src["success"]), episodes=int(src["episodes"])))
            if sum(r["successes"] for r in subgroup) != success:
                raise ValueError(f"5090 task/aggregate mismatch for {pair}/{mode}")
            task_rows.extend(subgroup)

            dense_successes = []
            mode_successes = []
            for suite, task in task_keys:
                before = thor_tasks[pair, "dense", suite, task]
                after = thor_tasks[pair, mode, suite, task]
                key_columns = ("episode_id", "init", "seed")
                if any(before[k] != after[k] for k in key_columns) or after["init"] != "0":
                    raise ValueError(f"Thor episode mismatch for {pair}/{mode}/{suite}/{task}")
                dense_successes.append(int(before["success"]))
                mode_successes.append(int(after["success"]))
            row = thor[pair, mode]
            n, success = len(mode_successes), sum(mode_successes)
            if (int(row["n"]), int(row["success"])) != (n, success) or n != 13:
                raise ValueError(f"Thor task/aggregate mismatch for {pair}/{mode}")
            differences = [after - before for before, after in zip(dense_successes, mode_successes, strict=True)]
            thor_rows.append(dict(condition=mode, successes=success, episodes=n,
                                  gained=differences.count(1), lost=differences.count(-1)))
        dest = out / pair
        dest.mkdir(parents=True, exist_ok=True)
        write(dest / "success_primary.csv", primary_rows, AGGREGATE_COLUMNS)
        write(dest / "success_by_task_primary.csv", task_rows, TASK_COLUMNS)
        write(dest / "success_thor.csv", thor_rows, AGGREGATE_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ref", default="5856edde89032a9edafedc272d8c5619074f6775")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    normalize(args.repo, args.ref, args.out)


if __name__ == "__main__":
    main()
