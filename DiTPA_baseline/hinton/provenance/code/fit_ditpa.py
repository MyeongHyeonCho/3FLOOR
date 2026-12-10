"""DiTPA S2 schedule fit (whole-step reuse), any pair. CPU only.

  python fit_ditpa.py --pair pi-libero --steps 10 --layers 18 --calib work/pi05/calib/out --maps maps --n 4 2

Input: one JSON per calibration episode with "calls_detail": [{"cos": [steps-1][layers][2 (attn, mlp)],
"mse_skip": [steps-1]}, ...], where cos[k-1] = cosine(branch output at step k-1, at step k) and mse_skip[k-1] = action MSE
(normalized space) of skipping step k alone (every cell of step k reuses step k-1) versus the dense chunk.

Rule (plan "10단계(수정본)" A):
  1. step score s_k (k = 1..steps-1; step 0 is never a candidate): mean over the 2*layers cells of the cosine,
     averaged over calls with equal weight per episode (episode mean of call means, then mean over episodes);
     min over cells and calls is recorded as well.
  2. tau = the largest value such that #{k : s_k >= tau} >= ceil(1.5 n)  (= the ceil(1.5n)-th largest s_k).
  3. candidates = {k : s_k >= tau}; score = median over all calibration calls (pooled) of mse_skip[k].
  4. schedule = the n candidates with the smallest median MSE. Every cell of those steps reuses the last computed step.
Output: maps/ditpa_d<round(100 n/steps)>.json in the Threshold map format (pair, steps, layers, plan,
always_compute_steps, max_consecutive_reuse, rule, profile_episodes, cells) plus "condition" and "ditpa" (fit table).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

BRANCHES = ("attn", "mlp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--saturate", action="store_true",
                    help="n with ceil(1.5n) > steps-1: every step 1..steps-1 is a candidate (tau = lowest score), "
                         "i.e. the cosine filter is vacuous and the n smallest-MSE steps are chosen")
    ap.add_argument("--saved-fraction", default=None, help="python 'module:function' taking the plan (optional)")
    a = ap.parse_args()
    S, L = a.steps, a.layers
    files = sorted(a.calib.glob("*.json"))
    if not files:
        raise SystemExit(f"no calibration episodes in {a.calib}")
    ep_mean, ep_ids, all_mse, all_min, sources, n_calls = [], [], [], [], [], 0
    cell_sum = np.zeros((S - 1, L, 2))
    for f in files:
        rec = json.loads(f.read_text())
        calls = rec["calls_detail"]
        cos = np.asarray([c["cos"] for c in calls], np.float64)          # (calls, S-1, L, 2)
        mse = np.asarray([c["mse_skip"] for c in calls], np.float64)     # (calls, S-1)
        if cos.shape[1:] != (S - 1, L, 2) or mse.shape[1:] != (S - 1,):
            raise SystemExit(f"shape mismatch in {f}: {cos.shape} {mse.shape}")
        ep_mean.append(cos.mean(axis=(2, 3)).mean(0))                    # (S-1,)
        cell_sum += cos.mean(0)
        all_min.append(cos.min(axis=(2, 3)))                             # (calls, S-1)
        all_mse.append(mse)
        n_calls += len(calls)
        ep_ids.append(rec.get("id", f.stem))
        sources.append({"episode": rec.get("id", f.stem), "calls": len(calls),
                        "json_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                        "driver_equal_all_calls": all(c.get("driver_equal", True) for c in calls)})
    s = np.mean(ep_mean, 0)                      # (S-1,) step score, equal episode weight
    cell_cos = cell_sum / len(files)             # (S-1, L, 2) equal episode weight
    mins = np.concatenate(all_min).min(0)
    mse = np.concatenate(all_mse)                # (calls, S-1)
    med = np.median(mse, 0)
    table = [{"step": k, "cos_mean": float(s[k - 1]), "cos_min_cell_call": float(mins[k - 1]),
              "mse_skip_median": float(med[k - 1]), "mse_skip_mean": float(mse[:, k - 1].mean()),
              "mse_skip_p90": float(np.percentile(mse[:, k - 1], 90))} for k in range(1, S)]
    a.maps.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in a.n:
        need = math.ceil(1.5 * n)
        saturated = need > S - 1
        if saturated and not (a.saturate and n <= S - 1):
            raise SystemExit(f"n={n}: needs {need} candidates, only {S - 1} steps")
        tau = float(np.sort(s)[::-1][min(need, S - 1) - 1])
        cand = [k for k in range(1, S) if s[k - 1] >= tau]
        chosen = sorted(sorted(cand, key=lambda k: (med[k - 1], k))[:n])
        plan, cells = [], []
        for layer in range(L):
            for b in BRANCHES:
                last = 0
                for k in range(S):
                    reuse = k in chosen
                    if reuse:
                        plan.append([k, layer, b])
                    else:
                        last = k
                    cells.append(dict(step=k, layer=layer, branch=b, reuse=reuse,
                                      compared_step=(k - 1) if k else None, source_step=last, q10=None,
                                      cos_mean=float(cell_cos[k - 1, layer, BRANCHES.index(b)]) if k else None))
        cond = f"ditpa_d{round(100 * n / S)}"
        consec, run = 0, 0
        for k in range(S):
            run = run + 1 if k in chosen else 0
            consec = max(consec, run)
        obj = dict(pair=a.pair, condition=cond, threshold=None, steps=S, layers=L, plan=sorted(plan),
                   always_compute_steps=[0],
                   max_consecutive_reuse=None,
                   rule=("DiTPA S2 whole-step reuse: step score = mean over cells of cosine(out_{k-1}, out_k) "
                         "(FP32, whole branch output), equal episode weight; tau = ceil(1.5n)-th largest score; "
                         "among steps with score >= tau the n with the smallest median single-step-skip action MSE "
                         "vs dense; every cell of a chosen step reuses the last computed step"),
                   profile_episodes=sources, cells=cells,
                   ditpa=dict(n=n, candidates_needed=need, tau=tau, candidates=cand, chosen_steps=chosen,
                              reused_cells=len(plan), reused_cells_per_call=len(plan),
                              longest_consecutive_reused_steps=consec, calib_episodes=len(files), calib_calls=n_calls,
                              step_table=table, **({"saturated": True} if saturated else {})))
        if a.saved_fraction:
            import importlib
            mod, fn = a.saved_fraction.split(":")
            obj["ditpa"]["saved_fraction_nominal"] = float(getattr(importlib.import_module(mod), fn)(plan))
        p = a.maps / f"{cond}.json"
        p.write_text(json.dumps(obj, indent=1))
        out[cond] = {"path": str(p), "tau": tau, "candidates": cand, "chosen_steps": chosen, "reused_cells": len(plan),
                     **({"saturated": True} if saturated else {}),
                     **({"saved_fraction_nominal": obj["ditpa"]["saved_fraction_nominal"]} if a.saved_fraction else {})}
    rep = {"pair": a.pair, "calib_episodes": len(files), "calib_calls": n_calls, "step_table": table, "maps": out}
    (a.maps / f"ditpa_fit_{a.pair}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
