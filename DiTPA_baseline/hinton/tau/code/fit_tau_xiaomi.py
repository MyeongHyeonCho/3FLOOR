"""exp5 DiTPA-tau for xiaomi-robocasa (user request 12-06 23:00: fill the DiTPA bar of the counterpart's comparison figure).

Same rule as fit_tau.py (rule A = cell mean of the weighted P10, equal episode weight; candidates sequential against the
last computed step; plan tau grid 0.900-0.995), but the profile is the Hinton DiTPA calibration of this pair
(work/xiaomi-robocasa/calib, 48 Kitchen episodes), which holds only adjacent-step cosines cos(out_{k-1}, out_k).
The sequential rule compares step k with k-1 as long as no earlier step is a candidate, so the adjacent profile decides
C(tau) exactly up to the first candidate. Any tau that would need a non-adjacent pair is reported as "needs pair"
and gets no map. Outputs: maps/xiaomi-robocasa/tau/<name>.json, results/xiaomi-robocasa/tau/{tau_sweep.csv,fit_tau.json}.

  /usr/bin/python3 fit_tau_xiaomi.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import fit_tau as T

HERE = Path(__file__).resolve().parent
PAIR, N, L = "xiaomi-robocasa", 5, 36


def adjacent_q10():
    files = sorted((HERE / "work" / PAIR / "calib" / "out").glob("*.json"))
    vals, w = [], []
    for f in files:
        r = json.loads(f.read_text())
        c = np.asarray([x["cos"] for x in r["calls_detail"]], dtype=np.float64)     # (calls, N-1, L, 2)
        vals.append(c)
        w += [1 / (len(files) * len(c))] * len(c)
    v, w = np.concatenate(vals), np.asarray(w)
    q = {(l, b, k - 1, k): T.weighted_p10(v[:, k - 1, l, bi], w)
         for k in range(1, N) for l in range(L) for bi, b in enumerate(T.BRANCHES)}
    return q, {"source": "Hinton DiTPA calibration work/xiaomi-robocasa/calib (adjacent-step cosines only)",
               "episodes": len(files), "calls": int(len(v))}


def candidates(q, tau):
    last, cand = 0, []
    for k in range(1, N):
        if (0, "attn", last, k) not in q:
            return None                                  # needs a non-adjacent pair, not in the profile
        if T.score(q, L, last, k, "mean") >= tau:
            cand.append(k)
        else:
            last = k
    return cand


def main():
    q, src = adjacent_q10()
    fit = json.loads((HERE / "maps" / PAIR / f"ditpa_fit_{PAIR}.json").read_text())
    mse1 = {r["step"]: r["mse_skip_median"] for r in fit["step_table"]}
    scores = {k: T.score(q, L, k - 1, k, "mean") for k in range(1, N)}
    rows, maps = [], {}
    for tau in T.TAUS:
        cand = candidates(q, tau)
        if cand is None:
            rows.append(dict(pair=PAIR, tau=f"{tau:.3f}", rule="A", map="D_tau", candidates="needs pair", reuse_steps="",
                             reused_cells="", saving_cells="", calib_mse_median=""))
            continue
        # a single reused step k is the single-skip run of the calibration (k reuses k-1 in the dense state), so its
        # median MSE is the map's offline MSE; multi-step maps would need a state-aware measurement (none here)
        rows.append(dict(pair=PAIR, tau=f"{tau:.3f}", rule="A", map="D_tau", candidates=" ".join(map(str, cand)),
                         reuse_steps=" ".join(map(str, cand)), reused_cells=len(cand) * 2 * L,
                         saving_cells=len(cand) / N if cand else 0.0,
                         calib_mse_median=(mse1[cand[0]] if len(cand) == 1 else "") if cand else 0.0))
        if cand:
            maps.setdefault(tuple(cand), []).append(tau)
    out = {"pair": PAIR, "profile": src, "step_score_A_adjacent": scores, "mse_skip_median": mse1, "maps": {}}
    for sel, taus in maps.items():
        name = T.tname(min(taus), "mean")
        mse_rank = sorted([[k, mse1[k]] for k in sel], key=lambda x: x[1])
        T.write_map(PAIR, q, src, N, L, min(taus), "mean", list(sel), mse_rank, set(sel), [], name)
        out["maps"][name] = {"steps": list(sel), "tau_range": [min(taus), max(taus)], "saving": len(sel) / N}
    # main condition: the non-empty map closest to 40 % saving (only D_tau maps exist; n <= |C| with one candidate)
    if out["maps"]:
        main = min(out["maps"].items(), key=lambda kv: (abs(kv[1]["saving"] - 0.4), -kv[1]["saving"]))
        out["main_condition"] = {"map": main[0], "steps": main[1]["steps"], "saving_cells": main[1]["saving"],
                                 "tau_range": main[1]["tau_range"],
                                 "labels": [f"{t:.3f}/D_tau" for t in maps[tuple(main[1]["steps"])]]}
    dst = HERE / "results" / PAIR / "tau"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "tau_sweep.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (dst / "fit_tau.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    if "main_condition" in out:   # same layout as tau_eval_maps.py, read by export_tau.py
        mc = out["main_condition"]
        (dst / "eval_plan.json").write_text(json.dumps({"pair": PAIR, "maps": [
            {"label": "주 조건", "map": mc["map"], "steps": mc["steps"],
             "status": "run (dense: exp5 eval 재사용, 에피소드마다 같은 GPU)"}]}, indent=1, ensure_ascii=False))
    print("step score A (adjacent):", {k: round(v, 4) for k, v in scores.items()})
    print("maps:", out["maps"])
    print("main:", out.get("main_condition"))


if __name__ == "__main__":
    main()
