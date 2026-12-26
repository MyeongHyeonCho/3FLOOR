"""Check requested Thor fixed-frequency limits and sample real frequencies."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time


DEVFREQ = Path("/sys/class/devfreq")
CPUFREQ = Path("/sys/devices/system/cpu/cpufreq")
DOMAINS = {
    "gpc_hz": (DEVFREQ / "gpu-gpc-0", ""),
    "emc_hz": (DEVFREQ / "bwmgr", ""),
    **{p.name + "_khz": (p, "scaling_") for p in sorted(CPUFREQ.glob("policy*"))},
}


def read(path):
    return int(path.read_text().strip())


def limits():
    return {name: {side: read(path / f"{prefix}{side}_freq") for side in ("min", "max")}
            for name, (path, prefix) in DOMAINS.items()}


def require_fixed():
    settings = limits()
    moving = {name: value for name, value in settings.items()
              if value["min"] <= 0 or value["min"] != value["max"]}
    if moving or not any(name.endswith("_khz") for name in settings):
        raise RuntimeError(f"Thor GPU, EMC, and CPU limits must be fixed: {moving}")
    return settings


def sample(out):
    new = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=["started_ns", "stopped_ns", *DOMAINS])
        if new:
            writer.writeheader()
        while True:
            start = time.perf_counter_ns()
            row = {name: read(path / f"{prefix}cur_freq") for name, (path, prefix) in DOMAINS.items()}
            writer.writerow({"started_ns": start, "stopped_ns": time.perf_counter_ns(), **row})
            time.sleep(0.15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "fixed", "sample"))
    parser.add_argument("out", nargs="?", type=Path)
    args = parser.parse_args()
    if args.mode == "sample":
        sample(args.out)
    elif args.mode == "fixed":
        try:
            print(json.dumps(require_fixed(), indent=2))
        except RuntimeError as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
    else:
        print(json.dumps(limits(), indent=2))
