"""exp4 V4 SR report: results/sr/<cfg>/episodes.jsonl paired with exp2's 10-step baseline on the same GPU
(GPU1: exp2 results/stage3/base10; GPU0: results/ladder_sr/base10_gpu0). Exact McNemar, Wilson 95 % CI.
Average saving = (reused calls x per-reused-call saving) / calls for reuse maps; for skip20 = 1 - calls / base calls;
free_exact = valid-token MAC (results/pad_check.json).   python3 sr_report.py -> results/sr_report.{md,json}"""
import json
import math
from pathlib import Path

E = Path(__file__).resolve().parent
R = E / "results"
X2 = E.parent / "exp2_module_reuse" / "results"
BASE = {"1": X2 / "stage3" / "base10" / "episodes.jsonl", "0": X2 / "ladder_sr" / "base10_gpu0" / "episodes.jsonl"}
REF = {"M_40 (exp2, GPU1)": X2 / "stage3" / "M_40" / "episodes.jsonl"}
PER_REUSED = {k: v["saved_total"] for k, v in json.loads((R / "maps.json").read_text())["summary"].items()}
pad = json.loads((R / "pad_check.json").read_text())["summary"]
LABEL = {"free_exact": "padding token 제거 (정확)", "VA_p3": "VLM 16층 재사용, 연속 2회까지", "VB_p2": "VLM 14–16층 재사용, 한 번 걸러",
         "skip20": "호출 절반 (n_action_steps 20)"}


def load(f):
    out = {}
    for s in Path(f).read_text().splitlines():
        r = json.loads(s)
        out[(r["suite"], r["task"], r["init"])] = r
    return out


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    keys = sorted(set(a) & set(b))
    b10 = sum(1 for k in keys if a[k]["success"] and not b[k]["success"])
    b01 = sum(1 for k in keys if not a[k]["success"] and b[k]["success"])
    n = b10 + b01
    if n == 0:
        return 1.0, b10, b01, len(keys)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b10, b01) + 1)) / 2 ** n), b10, b01, len(keys)


rows = []
for cfg in ("free_exact", "VA_p3", "VB_p2", "skip20"):
    f = R / "sr" / cfg / "episodes.jsonl"
    if not f.exists():
        continue
    gpu = json.loads((R / "sr" / cfg / "config.json").read_text())["gpu"]
    D, B = load(f), load(BASE[gpu])
    k, n = sum(r["success"] for r in D.values()), len(D)
    calls = sum(r["n_calls"] for r in D.values())
    if cfg == "free_exact":
        sav = 1 - pad["mac_valid_GMAC"]["total"] / pad["mac_full_GMAC"]["total"]
    elif cfg == "skip20":
        sav = 1 - calls / sum(B[key]["n_calls"] for key in D)
    else:
        sav = sum(r["vlm_reused_calls"] for r in D.values()) / calls * PER_REUSED["VA_c1" if cfg == "VA_p3" else "VB_c1"]
    p, b10, b01, npair = mcnemar(B, D)
    kb = sum(B[key]["success"] for key in D)
    rows.append({"name": cfg, "label": LABEL[cfg], "gpu": gpu, "success": k, "n": n, "ci": wilson(k, n), "base_success": kb,
                 "p_vs_base": p, "base_only": b10, "cfg_only": b01, "avg_saving_total": sav,
                 "suite": {s: [sum(r["success"] for kk, r in D.items() if kk[0] == s), sum(1 for kk in D if kk[0] == s)]
                           for s in ("libero_spatial", "libero_10")}})
(R / "sr_report.json").write_text(json.dumps(rows, indent=1))
L = ["## exp4 V4: VLM 쪽 절감의 closed-loop 성공률 (π0.5, 학습 없음)", "",
     "조건: exp2와 같은 160 episode(Spatial 10 task × init 0–9, LIBERO-10 task 0/8/9 × init 0–19), 같은 episode seed와 call별 noise, "
     "eager, bf16, batch 1. 각 config는 같은 GPU에서 돌린 exp2 10-step 기준과 짝지어 비교합니다(GPU1 기준 147/160, GPU0 기준 150/160). "
     "GPU0·GPU1 모두 다른 사용자 작업과 공유 중이었습니다.", "",
     "| config | 방법 | GPU | 평균 절감(호출 전체 연산 대비) | 성공 (Spatial / LIBERO-10) | 95% CI | 같은 GPU 기준 | McNemar p (기준만 / config만) |",
     "|---|---|---|---|---|---|---|---|"]
for r in rows:
    s = r["suite"]
    L.append(f"| {r['name']} | {r['label']} | {r['gpu']} | {r['avg_saving_total'] * 100:.1f}% | {r['success']}/{r['n']} "
             f"({s['libero_spatial'][0]}/{s['libero_spatial'][1]}, {s['libero_10'][0]}/{s['libero_10'][1]}) | "
             f"{r['ci'][0] * 100:.0f}–{r['ci'][1] * 100:.0f}% | {r['base_success']}/{r['n']} | {r['p_vs_base']:.2g} ({r['base_only']} / {r['cfg_only']}) |")
(R / "sr_report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
