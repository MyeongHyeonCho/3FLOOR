"""exp3 SR report: GR00T N1.7 LIBERO-10 closed loop, step reduction vs module reuse.  python3 sr_report.py
Paired by (task, seed); exact McNemar (two-sided binomial on discordant pairs); Wilson 95 % CI."""
import json
import math
from pathlib import Path

E = Path(__file__).resolve().parent
R = E / "results"
cfgs = {c["name"]: c for c in json.loads((R / "configs.json").read_text())}
cfgs["base4"] = {"name": "base4", "family": "base", "saved": 0.0}
off = {r["name"]: r for r in json.loads((R / "report.json").read_text())}
ORDER = ["base4", "S3", "P_1", "M_P1", "S2", "P_2"]
LABEL = {"base4": "4-step 기준", "S3": "step 생략", "S2": "step 생략", "P_1": "연산 생략 (step 통째)", "M_P1": "연산 생략 (칸 단위)",
         "P_2": "연산 생략 (= 칸 단위 상한)"}


def load(c):
    out = {}
    f = R / "sr" / f"{c}.jsonl"
    for s in f.read_text().splitlines() if f.exists() else []:
        r = json.loads(s)
        out[(r["task_id"], r["seed"])] = 1 if r["success"] == "1.0" else 0
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(a, b):
    keys = sorted(set(a) & set(b))
    b10 = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    b01 = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    n = b10 + b01
    if n == 0:
        return 1.0, b10, b01, len(keys)
    m = min(b10, b01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n)
    return p, b10, b01, len(keys)


D = {c: load(c) for c in ORDER}
rows = []
for c in ORDER:
    k, n = sum(D[c].values()), len(D[c])
    lo, hi = wilson(k, n)
    p, b10, b01, npair = mcnemar(D["base4"], D[c]) if c != "base4" else (None, 0, 0, n)
    o = off.get(c, {})
    rows.append({"name": c, "label": LABEL[c], "saved": cfgs[c]["saved"], "success": k, "n": n, "ci": [lo, hi], "p_vs_base": p,
                 "base_succ_cfg_fail": b10, "base_fail_cfg_succ": b01, "off_median": o.get("median"), "off_mean": o.get("mean")})
pairs = []
for a_, b_ in (("S3", "M_P1"), ("S3", "P_1"), ("S2", "P_2")):
    p, b10, b01, npair = mcnemar(D[a_], D[b_])
    pairs.append({"a": a_, "b": b_, "p": p, "a_only": b10, "b_only": b01, "pairs": npair})
(R / "sr_report.json").write_text(json.dumps({"rows": rows, "pairs": pairs}, indent=1))
L = ["## exp3: GR00T N1.7 LIBERO-10 성공률 (closed loop, 학습 없음)", "",
     "조건: LIBERO-10 10 task × seed 3000–3015 = config당 160 episode, 모든 config가 같은 (task, seed) 목록(짝지은 비교), "
     "max 720 step, action 8 step 실행, GPU1(memory-only gate; 1–50 ep는 다른 사용자 작업과 공유), eager, bf16. 모델 1개를 모든 config가 공유하고, "
     "호출마다 config를 적용합니다(서버 시작 때 offline 분석 경로와 비트 단위로 같음을 확인). McNemar는 정확 이항검정입니다.", "",
     "| config | 방법 | 절감 | 성공 | 95% CI | 기준 대비 McNemar p (기준만 성공 / config만 성공) | offline 오차 중앙값 |", "|---|---|---|---|---|---|---|"]
for r in rows:
    pv = "—" if r["p_vs_base"] is None else f"{r['p_vs_base']:.2g} ({r['base_succ_cfg_fail']} / {r['base_fail_cfg_succ']})"
    om = "—" if r["off_median"] is None else f"{r['off_median']:.1e}"
    L.append(f"| {r['name']} | {r['label']} | {r['saved'] * 100:.1f}% | {r['success']}/{r['n']} | {r['ci'][0] * 100:.0f}–{r['ci'][1] * 100:.0f}% | {pv} | {om} |")
L += ["", "같은 절감끼리 짝지은 비교:"]
for p in pairs:
    L.append(f"- {p['b']} vs {p['a']}: {p['a']}만 성공 {p['a_only']}, {p['b']}만 성공 {p['b_only']} (짝 {p['pairs']}개), McNemar p = {p['p']:.2g}")
(R / "sr_report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
