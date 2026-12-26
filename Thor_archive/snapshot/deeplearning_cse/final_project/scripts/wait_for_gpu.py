#!/usr/bin/env python3
"""Wait without creating a CUDA context; --once returns 75 when busy."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpu_guard import check, wait_until_clear

p = argparse.ArgumentParser()
p.add_argument("--once", action="store_true")
p.add_argument("--interval", type=float, default=30)
args = p.parse_args()
if args.once:
    blockers, snap = check()
    print(json.dumps({"blockers": blockers, "snapshot": snap}, indent=2))
    sys.exit(75 if blockers else 0)
wait_until_clear(interval=args.interval)
