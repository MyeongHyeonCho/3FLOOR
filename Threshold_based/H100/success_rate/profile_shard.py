"""Partition dense profiling by episode key without changing the rollout runner."""
import argparse
from pathlib import Path

import runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", choices=("gr00t-robocasa", "xiaomi-robocasa"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.index < args.shards:
        parser.error("shard index must be between zero and shards minus one")

    planned = tuple(runner.jobs(args.pair, True))
    selected = planned[args.index::args.shards]
    if not selected:
        parser.error("empty shard")

    work = args.out.resolve() / args.pair
    targets = [work / "profile" / job["id"] / "episode.json" for job in selected]
    # A completed profile record is written by the original runner only after its CSV.
    if all(target.is_file() for target in targets):
        for job, target in zip(selected, targets, strict=True):
            previous = runner.read(target)
            if (previous["job"], previous["condition"], previous["map_sha256"]) != (job, "dense-profile", None):
                raise ValueError(f"Resume mismatch: {target}")
            if not target.with_name("samples.csv").is_file():
                raise ValueError(f"Missing completed profile CSV: {target}")
        return

    def shard_jobs(pair, profile):
        if pair != args.pair or not profile:
            raise ValueError("The shard wrapper only runs dense profiling for its assigned pair")
        return iter(selected)

    runner.jobs = shard_jobs
    runner.run(args.pair, work, True, "dense-profile", None)


if __name__ == "__main__":
    main()
