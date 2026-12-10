"""exp5 DiTPA-tau: DiTPA S2 with the paper's similarity-threshold candidate rule (ISCA 2026, Sec. IV-B), as specified
in the counterpart's plan "exp5_ditpa 추가: DiTPA S2의 유사도 임계값 후보 선정 반영" (12-06). The existing exp5 maps and
results are not touched.

  python3 fit_tau.py [--pairs pi-libero gr00t-libero gr00t-robocasa]

1. Cell value: for every (layer, branch, j, k), j < k, the weighted empirical P10 (equal episode weight) of the FP32
   cosine between the branch output at step j and at step k over the calibration calls. The algorithm is copied from the
   Threshold runner (TH_PROJECT/runner.py fit). Profile data:
     pi-libero, gr00t-libero : the Threshold profile itself (3FLOOR Threshold_based/5090/<pair>/profile.tar.gz, the same
                               26 LIBERO calibration episodes) -> the q10 values behind the Threshold maps (checked).
     gr00t-robocasa          : th_subsets.py cos_pairs (Hinton, the 48 Kitchen calibration episodes).
   Step score s(k, r) = over all layer x {attn, mlp} cells of q10(l, b, r, k): A = mean (main), B = min (auxiliary).
2. Candidates C(tau): last = 0; for k = 1..K-1: s(k, last) >= tau -> candidate, else last = k. Step 0 always computed.
   Single-step-skip MSE: the median from the DiTPA calibration (maps/<pair>/ditpa_fit_<pair>.json, Hinton). Maps:
   D_tau = all of C(tau); D_tau,n = the n candidates with the smallest MSE (n > |C| -> infeasible, not filled). Re-check
   on the final map with the real last computed step; violating steps are dropped and recorded.
3. Offline MSE of every map from the state-aware subset measurement (whole-step maps are subsets):
     pi-libero : subset_pi05.py on the exp2 saved calls, train 140 (selection, stands in for the calibration calls whose
                 observations were not saved) and test 140.
     GR00T     : th_subsets.py on the calibration calls (no held-out calls).
   Pareto (rule A, distinct maps over tau and n): cost = nominal saving (reused cells / all cells), accuracy = selection
   MSE median; the front point closest to 40 % saving is the "DiTPA-tau main condition".
Outputs: maps/<pair>/tau/*.json (Threshold map schema + rule fields), results/<pair>/tau/tau_sweep.csv, fit_tau.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FLOOR = Path.home() / "git/3FLOOR/Threshold_based/5090"
SPEC = {"pi-libero": (10, 18), "gr00t-libero": (4, 32), "gr00t-robocasa": (4, 32)}
BRANCHES = ("attn", "mlp")
TAUS = [round(0.900 + 0.005 * i, 3) for i in range(20)]          # 0.900 .. 0.995 (includes 0.94, 0.96, 0.98)
TH_CELLS = {"pi-libero": {0.94: 231, 0.96: 212, 0.98: 157}, "gr00t-libero": {0.94: 105, 0.96: 81, 0.98: 47}}


def flops_pi05(n_act=50, n_prefix=968, width=1024, mlp=4096, heads=8, kv_heads=1, head_dim=256, layers=18, max_action_dim=32):
    """Copy of exp2_module_reuse/x2core.flops_model (MAC per observation, action tokens only)."""
    kv = n_prefix + n_act
    attn = n_act * width * heads * head_dim + 2 * n_act * width * kv_heads * head_dim + 2 * heads * n_act * kv * head_dim \
        + n_act * heads * head_dim * width
    mlpm = 3 * n_act * width * mlp
    norms = 2 * width * 3 * width
    other = n_act * max_action_dim * width * 2 + 2 * width * width + 3 * width * width
    return {"attn": attn, "mlp": mlpm, "per_step": layers * (attn + mlpm + norms) + other}


def weighted_p10(values, weights):
    """Threshold runner rule: sort, first value whose cumulative weight reaches 0.10."""
    order = np.argsort(values, kind="stable")
    index = np.searchsorted(np.cumsum(weights[order]), .10 - 1e-12, side="left")
    return float(values[order[index]])


def q10_from_floor(pair):
    n, L = SPEC[pair]
    tf = FLOOR / pair / "profile.tar.gz"
    keys = [(l, b, j, k) for l, b in itertools.product(range(L), BRANCHES) for j, k in itertools.combinations(range(n), 2)]
    col = {key: i for i, key in enumerate(keys)}
    per_ep, weights, eps = [], [], []
    with tarfile.open(tf) as t:
        members = {m.name: m for m in t.getmembers()}
        names = sorted(x for x in members if x.endswith("episode.json"))
        for name in names:
            rec = json.loads(t.extractfile(members[name]).read())
            calls = rec["calls"]
            vals = np.full((calls, len(keys)), np.nan, np.float32)
            rows = csv.DictReader(io.TextIOWrapper(t.extractfile(members[name.replace("episode.json", "samples.csv")])))
            for r in rows:
                vals[int(r["call"]), col[(int(r["layer"]), r["branch"], int(r["ref_step"]), int(r["step"]))]] = float(r["cosine"])
            if not np.isfinite(vals).all():
                raise SystemExit(f"incomplete profile {name}")
            per_ep.append(vals)
            eps.append({"episode": rec["job"]["id"], "calls": calls})
    for e, v in zip(eps, per_ep):
        weights += [1 / (len(eps) * e["calls"])] * e["calls"]
    vals, w = np.concatenate(per_ep), np.asarray(weights)
    q = {key: weighted_p10(vals[:, i], w) for key, i in col.items()}
    src = {"source": f"3FLOOR Threshold_based/5090/{pair}/profile.tar.gz",
           "sha256": hashlib.sha256(tf.read_bytes()).hexdigest(), "episodes": len(eps), "calls": int(len(vals))}
    return q, src


def q10_from_subsets(pair):
    n, L = SPEC[pair]
    pairs = list(itertools.combinations(range(n), 2))
    per_ep, eps = [], []
    for f in sorted((HERE / "work" / pair / "subsets" / "out").glob("*.json")):
        r = json.loads(f.read_text())
        per_ep.append(np.asarray([c["cos_pairs"] for c in r["calls_detail"]]))     # (calls, pairs, L, 2)
        eps.append({"episode": r["id"], "calls": len(r["calls_detail"]), "gpu": r["gpu"]})
    if not eps:
        raise FileNotFoundError(f"no th_subsets output for {pair}")
    w = np.concatenate([[1 / (len(eps) * e["calls"])] * e["calls"] for e in eps])
    vals = np.concatenate(per_ep)
    q = {(l, b, j, k): weighted_p10(vals[:, pi, l, bi], w)
         for pi, (j, k) in enumerate(pairs) for l in range(L) for bi, b in enumerate(BRANCHES)}
    return q, {"source": "th_subsets.py cos_pairs (Hinton)", "episodes": len(eps), "calls": int(len(vals))}


def check_against_threshold(pair, q):
    """q10 values stored in the Threshold maps' cells must equal the recomputed ones; plan sizes must match."""
    n, L = SPEC[pair]
    out = {}
    for th, cells_expected in TH_CELLS.get(pair, {}).items():
        m = json.loads((FLOOR / pair / "maps" / f"th{th:.2f}.json").read_text())
        eq = sum(c["q10"] == q[(c["layer"], c["branch"], c["compared_step"], c["step"])] for c in m["cells"] if c["step"])
        tot = sum(1 for c in m["cells"] if c["step"])
        plan = []
        for l, b in itertools.product(range(L), BRANCHES):
            last = 0
            for k in range(1, n):
                if q[(l, b, last, k)] >= th:
                    plan.append((k, l, b))
                else:
                    last = k
        out[f"{th:.2f}"] = {"q10_equal": f"{eq}/{tot}", "plan_cells": len(plan), "threshold_map_cells": len(m["plan"]),
                            "plan_equal": sorted(map(tuple, m["plan"])) == sorted(plan) and len(m["plan"]) == cells_expected}
    return out


def score(q, L, r, k, agg):
    v = [q[(l, b, r, k)] for l in range(L) for b in BRANCHES]
    return float(np.mean(v)) if agg == "mean" else float(np.min(v))


def candidates(q, n, L, tau, agg):
    last, cand = 0, []
    for k in range(1, n):
        if score(q, L, last, k, agg) >= tau:
            cand.append(k)
        else:
            last = k
    return cand


def recheck(q, n, L, tau, agg, sel):
    last, keep, dropped = 0, [], []
    for k in range(1, n):
        if k in sel and score(q, L, last, k, agg) >= tau:
            keep.append(k)
            continue
        if k in sel:
            dropped.append(k)
        last = k
    return keep, dropped


def offline_mse(pair):
    """{part: {frozenset(steps): array of per-call MSE}} from the state-aware subset measurement, or {}."""
    if pair == "pi-libero":
        f = HERE / "results/pi-libero/subsets/subsets_pi05.npz"
        if not f.exists():
            return {}
        z = np.load(f)
        subs = [frozenset(int(k) for k in np.flatnonzero(r)) for r in z["subsets"]]
        return {p: {s: z["mse"][i, z["split"] == p] for i, s in enumerate(subs)} for p in ("train", "test")}
    files = sorted((HERE / "work" / pair / "subsets" / "out").glob("*.json"))
    if not files:
        return {}
    d = {}
    for f in files:
        for c in json.loads(f.read_text())["calls_detail"]:
            for x in c["subsets"]:
                d.setdefault(frozenset(x["S"]), []).append(x["mse"])
    d = {s: np.asarray(v) for s, v in d.items()}
    d[frozenset()] = np.zeros(len(next(iter(d.values()))))
    return {"calib": d, "episodes": len(files)}


def plan_of(steps, L):
    return [[k, l, b] for k in sorted(steps) for l in range(L) for b in BRANCHES]


def write_map(pair, q, src, n, L, tau, agg, cand, mse_rank, sel, dropped, name):
    last, cells = 0, []
    for k in range(n):
        reuse = k in sel
        for l in range(L):
            for b in BRANCHES:
                cells.append(dict(step=k, layer=l, branch=b, reuse=reuse, compared_step=last if k else None,
                                  source_step=last, q10=q[(l, b, last, k)] if k else None,
                                  step_score=score(q, L, last, k, agg) if k else None))
        if k and not reuse:
            last = k
    obj = dict(pair=pair, condition=name, threshold=None, tau=tau, steps=n, layers=L, plan=plan_of(sel, L),
               always_compute_steps=[0], max_consecutive_reuse=None, rule="ditpa_s2_tau", aggregation=agg,
               candidates=cand, selected=sorted(sel), mse_rank=mse_rank, dropped_on_recheck=dropped,
               reused_cells=len(sel) * 2 * L, profile=src,
               note=("whole-step reuse: every attn and mlp of a selected step returns the output of the last computed "
                     "step; Euler update, adaLN and gates are computed"), cells=cells)
    d = HERE / "maps" / pair / "tau"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(obj, indent=1))


def tname(tau, agg, n=None):
    return f"ditpa_dtau{round(tau * 1000):04d}_{'A' if agg == 'mean' else 'B'}" + (f"_n{n}" if n else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=list(SPEC))
    a = ap.parse_args()
    fl = flops_pi05()
    for pair in a.pairs:
        n, L = SPEC[pair]
        try:
            q, src = q10_from_floor(pair) if pair in ("pi-libero", "gr00t-libero") else q10_from_subsets(pair)
        except FileNotFoundError as e:
            print(pair, "profile not available yet:", e)
            continue
        chk = check_against_threshold(pair, q)
        fit = json.loads((HERE / "maps" / pair / f"ditpa_fit_{pair}.json").read_text())
        mse1 = {r["step"]: r["mse_skip_median"] for r in fit["step_table"]}
        om = offline_mse(pair)
        sel_part = "train" if pair == "pi-libero" else "calib"
        rows, points = [], {}
        for agg in ("mean", "min"):
            for tau in TAUS:
                cand = candidates(q, n, L, tau, agg)
                rank = sorted(cand, key=lambda k: (mse1[k], k))
                variants = [("D_tau", cand)] + [(f"n={m}", rank[:m]) for m in range(1, n)]
                for var, pick in variants:
                    feasible = var == "D_tau" or int(var[2:]) <= len(cand)
                    keep, dropped = recheck(q, n, L, tau, agg, set(pick)) if feasible else ([], [])
                    s = frozenset(keep)
                    row = {"pair": pair, "tau": f"{tau:.3f}", "rule": "A" if agg == "mean" else "B", "map": var,
                           "candidates": " ".join(map(str, cand)), "mse_rank": " ".join(map(str, rank)),
                           "feasible": int(feasible), "reuse_steps": " ".join(map(str, keep)) if feasible else "",
                           "dropped_on_recheck": " ".join(map(str, dropped)),
                           "reused_cells": len(keep) * 2 * L if feasible else "", "total_cells": n * 2 * L,
                           "saving_cells": round(len(keep) / n, 4) if feasible else "",
                           "saving_mac": round(len(keep) * L * (fl["attn"] + fl["mlp"]) / (n * fl["per_step"]), 4)
                           if feasible and pair == "pi-libero" else "",
                           "same_as_exp5": (f"ditpa n={len(keep)}" if keep and keep == list(range(1, len(keep) + 1))
                                            else ("dense" if feasible and not keep else "")),
                           "threshold_map_cells": TH_CELLS.get(pair, {}).get(tau, "") if var == "D_tau" and agg == "mean" else ""}
                    for part, d in om.items():
                        if part == "episodes" or not feasible or s not in d:
                            continue
                        row[f"{part}_mse_median"] = float(np.median(d[s]))
                        row[f"{part}_mse_p90"] = float(np.percentile(d[s], 90))
                    rows.append(row)
                    if feasible and agg == "mean" and keep and f"{sel_part}_mse_median" in row:
                        points.setdefault(s, (len(keep) / n, row[f"{sel_part}_mse_median"], []))[2].append(f"{tau:.3f}/{var}")
                    if var == "D_tau" and feasible and keep:
                        write_map(pair, q, src, n, L, tau, agg, cand, [[k, mse1[k]] for k in rank], keep, dropped,
                                  tname(tau, agg))
        # Pareto over distinct rule-A maps: maximize saving, minimize selection MSE
        front = sorted([(sv, m, sorted(s), lab) for s, (sv, m, lab) in points.items()
                        if not any((sv2 >= sv and m2 <= m) and (sv2 > sv or m2 < m) for sv2, m2, _ in points.values())])
        main_pt = min(front, key=lambda p: (abs(p[0] - 0.40), p[1])) if front else None
        if main_pt:
            tau_s, var = main_pt[3][0].split("/")
            tau = float(tau_s)
            cand = candidates(q, n, L, tau, "mean")
            rank = sorted(cand, key=lambda k: (mse1[k], k))
            m = None if var == "D_tau" else int(var[2:])
            keep, dropped = recheck(q, n, L, tau, "mean", set(cand if m is None else rank[:m]))
            write_map(pair, q, src, n, L, tau, "mean", cand, [[k, mse1[k]] for k in rank], keep, dropped,
                      tname(tau, "mean", m))
        out = HERE / "results" / pair / "tau"
        out.mkdir(parents=True, exist_ok=True)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / "tau_sweep.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)
        res = {"pair": pair, "profile": src, "threshold_check": chk, "mse_skip_median": mse1,
               "offline_mse": {"selection": sel_part, "available": bool(om)},
               "pareto_front_rule_A": [{"saving_cells": p[0], f"{sel_part}_mse_median": p[1], "steps": p[2], "labels": p[3]}
                                       for p in front],
               "main_condition": None if not main_pt else {"saving_cells": main_pt[0], "steps": main_pt[2],
                                                           "labels": main_pt[3], "map": tname(tau, "mean", m)},
               "score_A": {f"{r}->{k}": round(score(q, L, r, k, "mean"), 5) for r, k in itertools.combinations(range(n), 2)},
               "score_B": {f"{r}->{k}": round(score(q, L, r, k, "min"), 5) for r, k in itertools.combinations(range(n), 2)}}
        (out / "fit_tau.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"== {pair}: profile {src['source']} ({src['episodes']} ep, {src['calls']} calls); Threshold check {chk}")
        for agg in ("A", "B"):
            print(f" rule {agg}: " + " | ".join(f"{r['tau']}:{r['reuse_steps'] or '-'}" for r in rows
                                                 if r["rule"] == agg and r["map"] == "D_tau"))
        print(" main:", res["main_condition"])


if __name__ == "__main__":
    main()
