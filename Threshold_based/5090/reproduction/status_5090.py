"""Read-only official rollout counts for the current 5090 threshold experiment."""
from pathlib import Path
import json
import time
import argparse

ROOT=Path(__file__).resolve().parent
PAIRS=("pi-libero","gr00t-libero")
CONDS=("dense","th0.98","th0.96","th0.94")


def show():
    profile=0
    closed=0
    timing=0
    maps=0
    print(time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    for pair in PAIRS:
        base=ROOT/pair
        nprofile=len(list((base/"profile").glob("*/episode.json")))
        nmaps=len(list((base/"maps").glob("th*.json")))
        neval=[len(list((base/"eval"/mode).glob("*.json"))) for mode in CONDS]
        ntime=sum((base/"latency"/f"{mode}.json").is_file() for mode in CONDS)
        print(f"{pair}: 프로파일 {nprofile}/26 · 맵 {nmaps}/3 · "
              + " / ".join(f"{m} {n}/130" for m,n in zip(CONDS,neval))
              + f" · 지연시간 {ntime}/4")
        profile+=nprofile
        maps+=nmaps
        closed+=sum(neval)
        timing+=ntime
    gate=ROOT/"parallel_conformance.json"
    if gate.is_file():
        audit=json.loads(gate.read_text())
        matched=sum(not row["differences"] for row in audit["checks"])
        print(f"직렬·병렬 액션 일치 {matched}/{len(audit['checks'])}")
    print(f"프로파일 {profile}/52 · 맵 {maps}/6 · 최종 롤아웃 {closed}/1040 · GPU 단독 지연시간 {timing}/8",flush=True)
    published=ROOT/"5090-published.json"
    if published.is_file():
        print(f"GitHub 업로드 검증 완료 · {json.loads(published.read_text())['url']}",flush=True)
        return True
    if (ROOT/"5090-complete.json").is_file():
        print("최종 측정 완료 · 플롯 및 GitHub 업로드 검증 중",flush=True)
    return False


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--watch",action="store_true")
    p.add_argument("--interval",type=int,default=15)
    a=p.parse_args()
    try:
        while not show() and a.watch:
            time.sleep(max(2,a.interval))
    except KeyboardInterrupt:
        pass
