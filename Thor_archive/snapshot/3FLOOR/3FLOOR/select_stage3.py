"""After stage 2: choose stage-3 configs from results/stage2.json (G2 rule) and export fixed maps for Thor. CPU only.

    python select_stage3.py            -> configs_stage3/*.json, configs_stage3/selection.json, thor/maps/*.json

G2 pass (an M or D point beats S at the same saving): 10-step, S6, S4, the better of U/A at 40 %, and the better of M/D at
40 % and at 60 %. G2 fail: 10-step, S6, S4 and the single best non-S config (lowest MSE relative to S at 40 % or 60 %).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CFG = HERE / "configs_stage3"
MAPS = HERE / "thor/maps"


def to_map(plan, n=10):
    mp = {}
    for k, l, m in sorted(plan):
        mp.setdefault(str(k), {}).setdefault(str(l), []).append(m)
    return {"num_steps": n, "map": mp, "guards": {"always_compute_steps": [0, n - 1], "max_consecutive_reuse": 2}}


def cfg_json(name, cfgs, q4):
    c = q4["configs"].get(name, {})
    meta = {"q4_test_mse": c.get("mse"), "q4_test_ci95": c.get("ci95"), "saved_measured_q4": c.get("saved")}
    if name.startswith("D_"):
        return {"name": name, "family": "D", "delta": float(name[2:]), **meta}
    src = cfgs[name]
    out = {"name": name, "family": src["family"], "saved_nominal": src["saved_nominal"], **meta}
    if "steps" in src:
        out["steps"] = src["steps"]
    else:
        out["plan"] = src["plan"]
    return out


PRIO = {"U": 0, "A": 1, "M": 2, "Msim": 3, "D": 4}  # ties (identical maps at the guard cap): prefer the simplest fixed map


def main():
    s2 = json.loads((RES / "stage2.json").read_text())
    q4 = s2["q4"]
    cfgs = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    m = q4["matched"]
    pick = [("base10", "10-step baseline"), ("S6", "step reduction 40 %"), ("S4", "step reduction 60 %")]
    robust = bool(q4.get("G2_robust_pass")) and not q4["G2_pass"]
    if q4["G2_pass"] or robust:
        ua = [(f, m["0.4"][f]) for f in ("U", "A") if f in m["0.4"]]
        if ua:
            b = min(ua, key=lambda fr: (round(fr[1]["mse"], 12), PRIO[fr[0]]))[1]
            pick.append((b["name"], "better of U/A at 40 % (A cannot reach 40 %: max 24.7 %)"))
        for t in ("0.4", "0.6"):
            md = [(f, m[t][f]) for f in ("M", "D") if f in m[t]]
            if md:
                b = min(md, key=lambda fr: (round(fr[1]["mse"], 12), PRIO[fr[0]]))[1]
                pick.insert(3, (b["name"], f"better of M/D at {int(float(t) * 100)} %")) if t == "0.4" else pick.append((b["name"], f"better of M/D at {int(float(t) * 100)} %"))
        rule = "G2 pass" if not robust else ("G2 (pre-registered: mean MSE, paired 95% CI) FAILED, but M/D beats S on most paired calls "
                                             "(median / win rate) -> heavy-tailed errors; the G2-pass set is evaluated so SR decides")
    else:
        cand = []
        for t in ("0.4", "0.6"):
            sm = m[t]["S"]["mse"]
            cand += [(round(r["mse"] / sm, 9), PRIO[f], r["name"], t) for f, r in m[t].items() if f in ("U", "A", "M", "D")]
        ratio, _, name, t = min(cand)
        best_mse = next(r["mse"] for r in m[t].values() if r["name"] == name)
        same = sorted(r["name"] for f, r in m[t].items() if f != "S" and r["name"] != name and abs(r["mse"] - best_mse) < 1e-15)
        pick.append((name, f"G2 fail: best non-S config (MSE / S MSE = {ratio:.2f} at {int(float(t) * 100)} %)" + (f"; identical result: {', '.join(same)}" if same else "")))
        rule = "G2 fail (negative result): best config + baselines only"
    CFG.mkdir(exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    sel = {"rule": rule, "configs": []}
    for name, why in pick:
        c = {"name": "base10", "family": "S", "steps": 10} if name == "base10" else cfg_json(name, cfgs, q4)
        c["why"] = why
        p = CFG / f"{name}.json"
        p.write_text(json.dumps(c))
        sel["configs"].append({"name": name, "file": str(p.relative_to(HERE)), "why": why, "online": "delta" in c})
    # fixed maps for Thor: every M and U config of Q4 (small JSONs), plus step baselines are just --steps n
    for name, c in cfgs.items():
        if c["family"] in ("M", "U", "A", "Msim"):
            mp = to_map(c["plan"])
            mp.update({"name": name, "saved_nominal": c["saved_nominal"], "source": "exp2 Q4 (Hinton)",
                       "q4_test_mse": q4["configs"].get(name, {}).get("mse")})
            (MAPS / f"{name}.json").write_text(json.dumps(mp))
    sel["has_online"] = any(c["online"] for c in sel["configs"])
    (CFG / "selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
