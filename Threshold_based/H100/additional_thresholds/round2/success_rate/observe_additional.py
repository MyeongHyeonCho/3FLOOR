"""Report the new H100 success-only arms and verify paired task inputs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BASELINE = ROOT.parent / "results"
LOGS = ROOT / "logs"
SCHEDULE = (
    ("gr00t-robocasa", "th0.82"),
    ("xiaomi-robocasa", "th0.76"),
    ("gr00t-robocasa", "th0.78"),
    ("xiaomi-robocasa", "th0.72"),
)
PER_CONDITION = 240


def load(path):
    return json.loads(path.read_text())


def paired_inputs(pair, condition):
    planned = load(RESULTS / "plan.json")[pair]["eval"]
    paths = sorted((RESULTS / pair / "eval" / condition).glob("*.json"))
    expected = {job["id"] for job in planned}
    if len(expected) != PER_CONDITION or {path.stem for path in paths} != expected:
        raise ValueError(f"Unexpected rollout keys for {pair}/{condition}")
    scene_keys = ("job", "initial_state", "instruction")
    rgb_changes = 0
    for path in paths:
        dense = load(BASELINE / pair / "eval" / "dense" / path.name)
        new = load(path)
        if any(new[key] != dense[key] for key in scene_keys):
            raise ValueError(f"Paired dense input mismatch for {pair}/{condition}/{path.name}")
        rgb_changes += new["initial_observation"] != dense["initial_observation"]
    print(f"{pair} {condition} paired initial states and instructions verified "
          f"for {PER_CONDITION} episodes; RGB mismatches: {rgb_changes}", flush=True)


def launcher_alive():
    path = LOGS / "launcher.pid"
    try:
        pid = int(path.read_text())
        command = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return False
    return any(Path(arg.decode(errors="replace")).name == "run_additional.sh" for arg in command)


def latest_memory(log_dir):
    file = log_dir / "gpu-memory.csv"
    if not file.is_file():
        return None
    peak, last = 0, None
    with file.open() as rows:
        for row in rows:
            columns = row.split(",")
            if len(columns) != 3:
                continue
            value = columns[1].strip().partition(" ")[0]
            if value.isdigit():
                last = int(value)
                peak = max(peak, last)
    return {"last": last, "peak": peak} if last is not None else None


def progress():
    entries = []
    finished = 0
    for pair, condition in SCHEDULE:
        episodes = sum(1 for _ in (RESULTS / pair / "eval" / condition).glob("*.json"))
        entries.append({"pair": pair, "condition": condition, "completed": episodes, "total": PER_CONDITION})
        finished += episodes
    total = PER_CONDITION * len(SCHEDULE)
    status = LOGS / "status"
    result = {
        "overall": {
            "completed_pct": round(100 * finished / total, 2),
            "remaining_pct": round(100 * (total - finished) / total, 2),
            "completed_episodes": finished,
            "remaining_episodes": total - finished,
            "total_episodes": total,
        },
        "status": status.read_text().strip() if status.is_file() else "pending",
        "active": launcher_alive(),
        "counts": entries,
    }
    current = LOGS / "current"
    if current.is_file() and (pointer := current.read_text().strip()):
        log_dir = Path(pointer)
        result["log_directory"] = str(log_dir)
        if memory := latest_memory(log_dir):
            result["gpu_memory_mib"] = memory
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--schedule", action="store_true", help="Print shell-friendly model and threshold pairs")
    mode.add_argument("--verify", nargs=2, metavar=("PAIR", "CONDITION"), help="Validate paired dense initial states")
    args = parser.parse_args()
    if args.schedule:
        for pair, condition in SCHEDULE:
            print(pair, condition)
    elif args.verify:
        if tuple(args.verify) not in SCHEDULE:
            parser.error("expected an additional model and threshold from the schedule")
        paired_inputs(*args.verify)
    else:
        progress()


if __name__ == "__main__":
    main()
