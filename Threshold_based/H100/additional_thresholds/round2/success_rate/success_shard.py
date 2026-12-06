"""Run one success-only shard with validated, restartable episode records."""

import argparse
from pathlib import Path

import runner


PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
RUNTIME_KEYS = ("hostname", "gpu", "gpu_uuid", "torch_version", "cuda_version")
CANONICAL_PROFILE = "PnPCounterToCab_s100"


def episode_valid(path, job, condition, map_sha, runtime, native_steps):
    row = runner.read(path)
    identity = (row["job"], row["condition"], row["map_sha256"])
    if identity != (job, condition, map_sha):
        raise ValueError(f"Episode identity mismatch: {path}")
    if any(row.get(key) != runtime[key] for key in RUNTIME_KEYS):
        raise ValueError(f"Episode runtime differs from the verified profile: {path}")
    if (row.get("evaluation_schedule") != "success-only" or row.get("latency_ms") != []
            or row.get("latency_include_from") is not None):
        raise ValueError(f"Expected a success-only episode: {path}")
    counts = (row["calls"], row["steps_env"])
    if (type(row["success"]) is not bool or row["steps_native"] != native_steps
            or row["steps"] != native_steps
            or any(type(value) is not int or value < 1 for value in counts)
            or row["steps_env"] > job["cap"]):
        raise ValueError(f"Invalid rollout status or counts: {path}")
    if not all(row.get(key) for key in ("initial_state", "initial_observation", "instruction")):
        raise ValueError(f"Missing paired-input provenance: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=PAIRS, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--task", action="append", choices=tuple(runner.KITCHEN))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.index < args.shards:
        parser.error("shard index must be between zero and shards minus one")

    native_steps, _, thresholds = runner.SPECS[args.pair]
    if args.condition not in ("dense", *(f"th{threshold}" for threshold in thresholds)):
        parser.error(f"unknown condition for {args.pair}: {args.condition}")
    work = args.out.resolve() / args.pair
    _, map_sha = runner.static_map(args.pair, work, args.condition)
    runtime = runner.read(work / "profile" / CANONICAL_PROFILE / "episode.json")

    selected = [job for job in runner.jobs(args.pair, False) if args.task is None or job["task"] in args.task]
    selected = selected[args.index::args.shards]
    if not selected:
        parser.error("empty shard")
    episode_dir = work / "eval" / args.condition

    pending = []
    for job in selected:
        path = episode_dir / f"{job['id']}.json"
        if path.is_file():
            episode_valid(path, job, args.condition, map_sha, runtime, native_steps)
        else:
            pending.append(job)

    if not pending:
        print(f"{args.pair} {args.condition} shard {args.index}/{args.shards}: {len(selected)} verified")
        return
    if args.check_only:
        raise ValueError(f"{args.pair} {args.condition} shard {args.index}/{args.shards}: {len(pending)} missing")

    def shard_jobs(pair, profile):
        if pair != args.pair or profile:
            raise ValueError("This shard only runs success evaluation for its assigned pair")
        return iter(pending)

    print(f"{args.pair} {args.condition} shard {args.index}/{args.shards}: "
          f"{len(pending)} pending, {len(selected) - len(pending)} verified", flush=True)
    runner.jobs = shard_jobs
    runner.run(args.pair, work, False, args.condition, None, evaluation="success")
    for job in pending:
        episode_valid(episode_dir / f"{job['id']}.json", job, args.condition, map_sha, runtime, native_steps)


if __name__ == "__main__":
    main()
