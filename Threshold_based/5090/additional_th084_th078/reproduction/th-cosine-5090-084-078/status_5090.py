#!/usr/bin/env python3
"""Show the additional 5090 LIBERO evaluations and publication status."""

import argparse
import json
from datetime import datetime
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
PAIRS = ("pi-libero", "gr00t-libero")
CONDITIONS = ("th0.84", "th0.82", "th0.80", "th0.78")
EPISODES = 130


def show():
    print(datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S %Z"))
    total_maps = total_rollouts = total_timing = total_component = 0
    for pair in PAIRS:
        base = ROOT / pair
        maps = sum((base / "maps" / f"{cond}.json").is_file() for cond in CONDITIONS)
        rollouts = [len(list((base / "eval" / cond).glob("*.json"))) for cond in CONDITIONS]
        timing = sum((base / "latency" / f"{cond}.json").is_file() for cond in CONDITIONS)
        component = sum((ROOT / "component" / pair / f"{cond}.json").is_file() for cond in CONDITIONS)
        counts = " · ".join(f"{cond} {done}/{EPISODES}" for cond, done in zip(CONDITIONS, rollouts))
        print(f"{pair}  맵 {maps}/{len(CONDITIONS)} · {counts} · E2E {timing}/{len(CONDITIONS)} · action {component}/{len(CONDITIONS)}")
        total_maps += maps
        total_rollouts += sum(rollouts)
        total_timing += timing
        total_component += component

    gate = ROOT / "parallel_conformance.json"
    if gate.is_file():
        rows = json.loads(gate.read_text())["checks"]
        matched = sum(not row["differences"] for row in rows)
        print(f"직렬·병렬 일치 검사 {matched}/{len(rows)}")

    count = len(PAIRS) * len(CONDITIONS)
    print(f"합계  맵 {total_maps}/{count} · 최종 롤아웃 {total_rollouts}/{count * EPISODES} · E2E {total_timing}/{count} · action {total_component}/{count}")
    published = ROOT / "5090-published.json"
    if published.is_file():
        print(f"GitHub 업로드 확인 · {json.loads(published.read_text())['url']}", flush=True)
        return True
    units = ("threefloor-th5090-084-078", "threefloor-th5090-084-078-component", "threefloor-th5090-084-078-publish")
    for unit in units:
        status = subprocess.run(["systemctl", "--user", "is-failed", "--quiet", unit], check=False)
        if status.returncode == 0:
            print(f"실행 오류 · journalctl --user -u {unit} -n 30 --no-pager", flush=True)
            return True
    if (ROOT / "component" / "component-complete.json").is_file():
        print("측정 완료 · 결과 검증 및 GitHub 업로드 중", flush=True)
    elif (ROOT / "5090-complete.json").is_file():
        print("롤아웃·E2E 완료 · action 구간 측정 중", flush=True)
    elif not gate.is_file():
        print("직렬·병렬 일치 검사 진행 중", flush=True)
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    try:
        while not show() and args.watch:
            time.sleep(max(2, args.interval))
    except KeyboardInterrupt:
        pass
