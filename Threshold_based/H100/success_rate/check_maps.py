"""Check H100 map identity and record equivalent reuse schedules."""
import argparse
from collections import defaultdict
from pathlib import Path

import runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    overview = {}
    manifest = runner.read(args.out / "plan.json")
    for pair in ("gr00t-robocasa", "xiaomi-robocasa"):
        n, layers, thresholds = runner.SPECS[pair]
        work = args.out / pair
        jobs = list(runner.jobs(pair, True))
        if manifest[pair]["thresholds"] != list(thresholds) or manifest[pair]["profile"] != jobs:
            raise ValueError(f"{pair} threshold or profile keys differ from plan.json")
        if manifest[pair]["eval"] != list(runner.jobs(pair, False)):
            raise ValueError(f"{pair} evaluation keys differ from plan.json")
        expected_files = {f"th{threshold}.json" for threshold in thresholds}
        if {file.name for file in (work / "maps").glob("th*.json")} != expected_files:
            raise ValueError(f"{pair} profile map filenames differ from planned thresholds")
        profile_sources = []
        profile_runtimes = set()
        for job in jobs:
            path = work / "profile" / job["id"]
            record = runner.read(path / "episode.json")
            if (record["job"], record["condition"], record["steps"]) != (job, "dense-profile", n):
                raise ValueError(f"Invalid completed profile at {path}")
            profile_runtimes.add(tuple(record[key] for key in (
                "hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version",
            )))
            profile_sources.append({
                "episode": job["id"], "calls": record["calls"],
                "csv_sha256": runner.digest(path / "samples.csv"),
            })
        if len(profile_runtimes) != 1:
            raise ValueError(f"{pair} profile mixed devices or runtimes")
        duplicates = defaultdict(list)
        maps = []
        for threshold in thresholds:
            condition = f"th{threshold}"
            data = runner.read(work / "maps" / f"{condition}.json")
            plan, checksum = runner.static_map(pair, work, condition)
            if data["threshold"] != threshold:
                raise ValueError(f"{pair}/{condition} has an inconsistent threshold")
            if data["profile_episodes"] != profile_sources:
                raise ValueError(f"{pair}/{condition} differs from the planned profile keys")
            duplicates[tuple(sorted(plan))].append(condition)
            maps.append({
                "condition": condition, "sha256": checksum, "reuse_cells": len(plan),
                "total_cells": n * layers * 2, "reuse_fraction": len(plan) / (n * layers * 2),
            })
        overview[pair] = {
            "profile_episode_count": len(jobs),
            "maps": maps,
            "identical_reuse_plans": [group for group in duplicates.values() if len(group) > 1],
        }
    runner.save(args.out / "map-verification.json", overview)


if __name__ == "__main__":
    main()
