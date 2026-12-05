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
CONDITIONS = ("th0.92", "th0.90")
EPISODES = 130


def show():
    print(datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S %Z"))
    total_maps = total_rollouts = total_timing = 0
    for pair in PAIRS:
        base = ROOT / pair
        maps = sum((base / "maps" / f"{cond}.json").is_file() for cond in CONDITIONS)
        rollouts = [len(list((base / "eval" / cond).glob("*.json"))) for cond in CONDITIONS]
        timing = sum((base / "latency" / f"{cond}.json").is_file() for cond in CONDITIONS)
        counts = " · ".join(f"{cond} {done}/{EPISODES}" for cond, done in zip(CONDITIONS, rollouts))
        print(f"{pair}  맵 {maps}/{len(CONDITIONS)} · {counts} · GPU 단독 지연시간 {timing}/{len(CONDITIONS)}")
        total_maps += maps
        total_rollouts += sum(rollouts)
        total_timing += timing

    gate = ROOT / "parallel_conformance.json"
    if gate.is_file():
        rows = json.loads(gate.read_text())["checks"]
        matched = sum(not row["differences"] for row in rows)
        print(f"직렬·병렬 일치 검사 {matched}/{len(rows)}")

    count = len(PAIRS) * len(CONDITIONS)
    print(f"합계  맵 {total_maps}/{count} · 최종 롤아웃 {total_rollouts}/{count * EPISODES} · 단독 지연시간 {total_timing}/{count}")
    published = ROOT / "5090-published.json"
    if published.is_file():
        print(f"GitHub 업로드 확인 · {json.loads(published.read_text())['url']}", flush=True)
        return True
    if (ROOT / "5090-complete.json").is_file():
        print("측정 완료 · 결과 검증 및 GitHub 업로드 중", flush=True)
        return False

    service = subprocess.run(
        ["systemctl", "--user", "is-active", "threefloor-th5090-extension.service"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    if service == "failed":
        print("실행 오류 · journalctl --user -u threefloor-th5090-extension -n 30 --no-pager", flush=True)
        return True
    if not gate.is_file():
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
