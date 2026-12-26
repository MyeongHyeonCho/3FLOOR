"""Stage 5: threshold sweep of the reuse criterion beyond the 59.6 % guard cap (user request 2026-12-04).

Criterion (fixed, one number): reuse cell (k, l, m) iff  sens[k, l, m] / MAC[m]  <  lambda
  sens = Q3 single-cell sensitivity (mean over 20 train calls of the action-MSE increase when only that cell reuses the
  previous step's output), MAC = expert FLOPs the cell removes. Guards relaxed: step 0 always computed (nothing to
  reuse), step 9 allowed, no limit on consecutive reuse -> up to 89.4 % of expert FLOPs. Raising lambda adds cells in
  ascending order of the ratio, so each family member is a superset of the previous one. "Mx_<t>" = smallest lambda whose
  map saves >= t.
"Mg_<t>" = the same criterion with the smallest consecutive-reuse limit c that allows t (c = 2 / 3 / 4 / none ->
cap 59.6 / 69.5 / 79.5 / 89.4 %), chosen per (layer, module) by the exact DP of stage 2 (steps 1..9) with lambda
bisected. Q3 measures reuse of the PREVIOUS step only, so long runs are under-estimated; Mg limits them.
Compared with step reduction S9..S1 (10-90 %), uniform reuse U (U_r1-6 guarded as in stage 2, U_r7-9 relaxed) and the
guarded stage-2 M maps (M_10-60).

    python sweep.py offline     # build configs, offline action MSE on the 140 test calls (gated, eager, batched 10)
    python sweep.py report      # tables + figure (CPU)
    python sweep.py srconfigs   # write configs_sweep/*.json for the closed-loop SR runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analyze as A
import x2core as X

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUTD = RES / "sweep"
TARGETS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SR_LEVELS = [70, 80, 90]  # pre-registered closed-loop set: S at each level + the reuse family (Mx or Mg) with the lower
                          # offline median MSE at that level (tie -> lower mean); 40/60 % points come from stage 3
CAP = {2: 0.596, 3: 0.695, 4: 0.795, None: 0.894}


def ratio_table():
    q3 = A.load_units("q3")
    sens = np.nanmean(q3["sens"], 0)                       # [k, l, m], k = 0 is NaN (nothing to reuse)
    cells = []
    for k in range(1, A.STEPS):
        for l in range(X.N_LAYERS):
            for mi, m in enumerate(X.MODULES):
                s = float(sens[k, l, mi])
                if np.isfinite(s):
                    cells.append((s / X.FLOPS["per_layer"][m], (k, l, m), s))
    cells.sort(key=lambda t: t[0])
    return cells


def map_threshold(cells, target):
    """Smallest prefix of the ratio-sorted cells whose saved fraction >= target (capped at all cells)."""
    plan, lam = [], None
    for r, c, _ in cells:
        if X.saved_fraction(plan) >= target - 1e-9:
            break
        plan.append(c)
        lam = r
    return plan, lam


def _dp(costs, c):
    """Subset of steps 1..9 minimizing sum(costs[k]) with no run of reused steps longer than c (None = no limit)."""
    best = {0: (0.0, [])}
    for k in range(1, A.STEPS):
        nxt = {}
        for run, (v, sel) in best.items():
            for r2, v2, s2 in ((0, v, sel), (run + 1, v + costs[k], sel + [k])):
                if c is not None and r2 > c:
                    continue
                r2 = min(r2, 99)
                if r2 not in nxt or v2 < nxt[r2][0]:
                    nxt[r2] = (v2, s2)
        best = nxt
    return min(best.values(), key=lambda t: t[0])[1]


def map_guarded(target, c):
    q3 = A.load_units("q3")
    sens = np.nanmean(q3["sens"], 0)
    ref = X.FLOPS["per_layer"]["mlp"]
    scale = np.nanmedian(sens[1:]) + 1e-30
    goal = min(target, CAP[c])

    def mk(lam):
        plan = []
        for l in range(X.N_LAYERS):
            for mi, m in enumerate(X.MODULES):
                costs = {k: float(sens[k, l, mi]) / scale - lam * X.FLOPS["per_layer"][m] / ref for k in range(1, A.STEPS)}
                plan += [(k, l, m) for k in _dp(costs, c)]
        return plan

    lo, hi = 0.0, 1.0
    while X.saved_fraction(mk(hi)) < goal - 1e-9 and hi < 1e12:
        hi *= 4
    for _ in range(50):
        mid = (lo + hi) / 2
        if X.saved_fraction(mk(mid)) >= goal - 1e-9:
            hi = mid
        else:
            lo = mid
    return mk(hi), hi


def build():
    cells = ratio_table()
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    cfgs = []
    for n in range(9, 0, -1):
        cfgs.append({"name": f"S{n}", "family": "S", "steps": n})
    for t in TARGETS:
        plan, lam = map_threshold(cells, t)
        cfgs.append({"name": f"Mx_{int(round(t * 100))}", "family": "Mx", "plan": plan, "lambda": lam,
                     "guards": {"always_compute_steps": [0], "max_consecutive_reuse": None}})
    for t in TARGETS:
        c = next(cc for cc in (2, 3, 4, None) if CAP[cc] >= t - 0.011)
        plan, lam = map_guarded(t, c)
        cfgs.append({"name": f"Mg_{int(round(t * 100))}", "family": "Mg", "plan": plan, "lambda_scaled": lam,
                     "guards": {"always_compute_steps": [0], "max_consecutive_reuse": c}})
    for r in range(1, 7):
        cfgs.append({**q4[f"U_r{r}"], "family": "U"})
    for r, comp in ((7, (0, 3, 6)), (8, (0, 5)), (9, (0,))):
        st = [k for k in range(A.STEPS) if k not in comp]
        cfgs.append({"name": f"U_r{r}", "family": "U", "plan": [(k, l, m) for k in st for l in range(X.N_LAYERS) for m in X.MODULES],
                     "guards": {"always_compute_steps": [0], "max_consecutive_reuse": None}})
    for t in (10, 20, 30, 40, 50, 60):
        cfgs.append({**q4[f"M_{t}"], "family": "M"})
    for c in cfgs:
        c["saved_nominal"] = X.saved_fraction(c["plan"]) if "plan" in c else 1 - c["steps"] / A.STEPS
        if "plan" in c:
            c["plan"] = [list(x) for x in c["plan"]]
            run = {}
            mx = 0
            for k in range(A.STEPS):
                for l in range(X.N_LAYERS):
                    for m in X.MODULES:
                        run[(l, m)] = run.get((l, m), 0) + 1 if [k, l, m] in c["plan"] else 0
                        mx = max(mx, run[(l, m)])
            c["max_run"] = mx
            c["reuses_step9"] = any(x[0] == A.STEPS - 1 for x in c["plan"])
    return cfgs


def offline():
    import gpu_gate
    OUTD.mkdir(parents=True, exist_ok=True)
    cfgs = build()
    (OUTD / "configs.json").write_text(json.dumps(cfgs))
    gpu_gate.status(f"sweep offline: {len(cfgs)} configs on 140 test calls")
    split = json.loads((RES / "split.json").read_text())
    A.eval_configs(split["test"], cfgs, "sweep")


def load_offline():
    cfgs = {c["name"]: c for c in json.loads((OUTD / "configs.json").read_text())}
    keys, suite, mse = [], [], {}
    for f in sorted(A.UNITS.glob("sweep_*.json")):
        d = json.loads(f.read_text())
        keys += d["keys"]
        suite += d["suite"]
        for n, v in d["mse"].items():
            mse.setdefault(n, []).extend(v)
    return cfgs, keys, suite, {n: np.asarray(v) for n, v in mse.items()}


def stats(v, ref=None):
    v = np.asarray(v)
    srt = np.sort(v)[::-1]
    bs = np.random.default_rng(0).choice(v, size=(2000, len(v)), replace=True).mean(1)  # percentile bootstrap of the mean
    o = {"n": int(len(v)), "mean": float(v.mean()), "ci95": float(1.96 * v.std(ddof=1) / np.sqrt(len(v))),
         "mean_boot_lo": float(np.percentile(bs, 2.5)), "mean_boot_hi": float(np.percentile(bs, 97.5)),
         "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
         "top5pct_share": float(srt[: max(1, len(v) // 20)].sum() / max(v.sum(), 1e-30))}
    if ref is not None:
        w = (v < ref).astype(float)
        o["win_frac_vs_S"] = float(w.mean())
        o["win_ci95"] = float(1.96 * np.sqrt(w.mean() * (1 - w.mean()) / len(w)))
        o["median_log10_ratio_vs_S"] = float(np.median(np.log10((v + 1e-12) / (ref + 1e-12))))
    return o


def report():
    cfgs, keys, suite, mse = load_offline()
    rows = []
    for n, c in cfgs.items():
        if n not in mse:
            continue
        sv = c["saved_nominal"]
        s_match = f"S{int(round(10 - sv * 10))}" if c["family"] != "S" else None
        ref = mse.get(s_match) if s_match and abs((1 - int(s_match[1:]) / 10) - sv) <= 0.051 else None
        rows.append({"name": n, "family": c["family"], "saved_nominal": sv, "lambda": c.get("lambda"), "max_run": c.get("max_run"),
                     "reuses_step9": c.get("reuses_step9"), "cells": len(c.get("plan", [])), "matched_S": s_match if ref is not None else None,
                     **stats(mse[n], ref)})
    out = {"criterion": "reuse (k,l,m) iff Q3 sensitivity / cell MACs < lambda; step 0 always computed; no consecutive limit",
           "conditions": "offline, eager, GPU1 RTX PRO 5000, 140 test calls (Spatial 70 + libero_10 70), batch 10, "
                         "same noise; MSE = per-call action MSE (50 x 7, normalized) vs 10-step",
           "rows": sorted(rows, key=lambda r: (r["family"], r["saved_nominal"]))}
    (OUTD / "offline_report.json").write_text(json.dumps(out, indent=1))
    figure(out["rows"])
    for r in out["rows"]:
        print(f"{r['name']:8s} {r['family']:3s} saved {r['saved_nominal'] * 100:5.1f}%  mean {r['mean']:.2e}  median {r['median']:.2e}  "
              f"p90 {r['p90']:.2e}  win vs {r['matched_S']}: {r.get('win_frac_vs_S', float('nan')):.2f}  maxrun {r['max_run']}")


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    COL = {"S": "#f47230", "Mx": "#257de0", "Mg": "#257de0", "M": "#257de0", "U": "#00b894"}
    LAB = {"S": "step reduction (S9..S1)", "Mg": "reuse, sensitivity threshold + minimal run limit (Mg)",
           "Mx": "reuse, sensitivity threshold, no run limit (Mx)", "M": "reuse, stage-2 map (run limit 2, step 9 computed)",
           "U": "reuse, uniform steps"}
    LS = {"S": "-", "Mx": ":", "Mg": "-", "M": "--", "U": "-"}
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, title in ((axes[0], "median", "median per-call action MSE"), (axes[1], "mean", "mean per-call action MSE (bootstrap 95% CI)")):
        for fam in ("S", "U", "Mx", "Mg"):  # stage-2 M (run limit 2, step 9 computed) ~= Mg up to 60 %: table only
            rr = sorted([r for r in rows if r["family"] == fam], key=lambda r: r["saved_nominal"])
            if not rr:
                continue
            x = [r["saved_nominal"] * 100 for r in rr]
            y = [r[key] for r in rr]
            hollow = fam == "Mx"
            ax.plot(x, y, ls=LS[fam], lw=2, color=COL[fam], marker="o", ms=8,
                    mfc="white" if hollow else COL[fam], mec=COL[fam] if hollow else "white", mew=2, label=LAB[fam], zorder=3 if fam == "Mg" else 2)
            if key == "mean":
                ax.vlines(x, [r["mean_boot_lo"] for r in rr], [r["mean_boot_hi"] for r in rr], color=COL[fam], lw=1.5, alpha=0.5)
        ax.set_yscale("log")
        ax.axvline(60, color="#8a8a8a", lw=1, ls=":", zorder=0)
        ax.set_xlabel("nominal expert FLOPs saved (%)", fontsize=9, color=TEXT2)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=TEXT2, length=0, labelsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Threshold sweep: action error vs expert FLOPs saved (pi0.5 LIBERO, 140 test calls, offline, eager, GPU1)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    (HERE / "figs").mkdir(exist_ok=True)
    fig.savefig(HERE / "figs/sweep_offline.png", dpi=130, facecolor="white")


def srconfigs():
    """Pre-registered SR set (rule in SR_LEVELS comment); writes configs_sweep/*.json + selection.json, prints paths."""
    cfgs = {c["name"]: c for c in json.loads((OUTD / "configs.json").read_text())}
    rep_ = {r["name"]: r for r in json.loads((OUTD / "offline_report.json").read_text())["rows"]}
    d = HERE / "configs_sweep"
    d.mkdir(exist_ok=True)
    order, why = [], {}
    for lv in SR_LEVELS:
        s = f"S{10 - lv // 10}"
        cand = [n for n in (f"Mg_{lv}", f"Mx_{lv}") if n in rep_]
        best = min(cand, key=lambda n: (round(rep_[n]["median"], 12), rep_[n]["mean"]))
        if lv == 90:  # Mg_90 and Mx_90 are the same map (all cells of steps 1-9)
            best = "Mx_90"
        why[lv] = {n: {"median": rep_[n]["median"], "mean": rep_[n]["mean"]} for n in cand} | {"chosen": best}
        order += [s, best]
    for n in order:
        (d / f"{n}.json").write_text(json.dumps(cfgs[n]))
    (d / "selection.json").write_text(json.dumps({"rule": "per level: S + reuse family (Mg/Mx) with lower offline median MSE", "levels": why,
                                                  "order": order}, indent=1))
    print(" ".join(str(d / f"{n}.json") for n in order))


def _jl(f):
    return {(r["suite"], r["task"], r["init"]): r for r in map(json.loads, f.read_text().splitlines()) if r} if f.exists() else {}


def mcnemar_p(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def srreport():
    """Closed-loop SR along the sweep, paired with the stage-3 10-step episodes (same seeds / noise, eager, GPU1).
    Optimal point (user decision 2026-12-04): per family, the largest saving reached by raising the threshold before the
    first level that fails [SR drop <= 5 pp vs 10-step AND not significantly lower (two-sided exact McNemar p < 0.05)]."""
    S3D, SWD = RES / "stage3", RES / "sweep_sr"
    base = _jl(S3D / "base10/episodes.jsonl")
    sel = json.loads((HERE / "configs_sweep/selection.json").read_text()) if (HERE / "configs_sweep/selection.json").exists() else {"order": []}
    fam_pts = {"step reduction": [("S6", S3D, 40), ("S4", S3D, 60)], "reuse": [("M_40", S3D, 40), ("M_60", S3D, 60)]}
    for n in sel["order"]:
        lv = 100 - 10 * int(n[1:]) if n.startswith("S") and n[1:].isdigit() else int(n.split("_")[1])
        fam_pts["step reduction" if n.startswith("S") else "reuse"].append((n, SWD, lv))
    out = {"conditions": "closed loop, eager, GPU1 RTX PRO 5000, LIBERO-Spatial tasks 0-9 x init 0-9 + libero_10 tasks 0, 8, 9 x init "
                         "0-19 (160 episodes), paired with the stage-3 10-step run (same seed and noise per episode)",
           "base10": {"success": sum(r["success"] for r in base.values()), "n": len(base)}, "families": {}}
    b_sr = out["base10"]["success"] / max(out["base10"]["n"], 1)
    for fam, pts in fam_pts.items():
        rows, stop = [], False
        for n, root, lv in sorted(pts, key=lambda t: t[2]):
            e = _jl(root / n / "episodes.jsonl")
            keys = [k for k in e if k in base]
            if not keys:
                rows.append({"name": n, "level": lv, "status": "not run"})
                continue
            k_s = sum(e[k]["success"] for k in keys)
            b = sum(1 for k in keys if base[k]["success"] and not e[k]["success"])
            c = sum(1 for k in keys if not base[k]["success"] and e[k]["success"])
            bk = sum(base[k]["success"] for k in keys)
            drop_pp = (bk - k_s) / len(keys) * 100
            p = mcnemar_p(b, c)
            ok = drop_pp <= 5.0 and not (b > c and p < 0.05)
            complete = len(keys) == len(base)
            rows.append({"name": n, "level": lv, "success": k_s, "n": len(keys), "complete": complete, "base_success_same_eps": bk,
                         "drop_pp": drop_pp, "base_ok_cfg_fail": b, "base_fail_cfg_ok": c, "mcnemar_p": p, "pass": ok})
        best = None
        for r in rows:
            if r.get("status") == "not run" or not r.get("complete"):
                break
            if not r["pass"]:
                stop = True
                break
            best = r
        out["families"][fam] = {"points": rows, "optimal": best["name"] if best else None,
                                "optimal_level": best["level"] if best else None, "search_ended_by_failure": stop}
    (OUTD / "sr_report.json").write_text(json.dumps(out, indent=1))
    srfigure(out)
    for fam, f in out["families"].items():
        print(fam, "optimal:", f["optimal"], f["optimal_level"])
        for r in f["points"]:
            print("  ", r)
    return out


def srfigure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from math import sqrt
    COL = {"step reduction": "#f47230", "reuse": "#257de0"}
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

    def wilson(k, n, z=1.96):
        p = k / n
        c = (p + z * z / (2 * n)) / (1 + z * z / n)
        h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return c - h, c + h
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bs, bn = out["base10"]["success"], out["base10"]["n"]
    if bn:
        ax.axhline(bs / bn * 100, color="#8a8a8a", lw=1, ls=":", zorder=0, label=f"10-step {bs}/{bn}")
        ax.axhspan(bs / bn * 100 - 5, bs / bn * 100, color="#8a8a8a", alpha=0.08, lw=0)
    for i, (fam, f) in enumerate(out["families"].items()):
        pts = [r for r in f["points"] if r.get("n")]
        if not pts:
            continue
        x = [r["level"] + (i - 0.5) * 1.6 for r in pts]
        y = [r["success"] / r["n"] * 100 for r in pts]
        for xx, r in zip(x, pts):
            lo, hi = wilson(r["success"], r["n"])
            ax.plot([xx, xx], [lo * 100, hi * 100], color=COL[fam], lw=2, alpha=0.5)
        ax.plot(x, y, color=COL[fam], lw=2, marker="o", ms=8, mec="white", mew=2, label=f"{fam}" + (f" (optimal: {f['optimal']})" if f["optimal"] else ""))
        for xx, r in zip(x, pts):  # labels outside the CI bar: reuse above, step reduction below
            lo, hi = wilson(r["success"], r["n"])
            ax.text(xx, hi * 100 + 0.8 if fam == "reuse" else lo * 100 - 2.6, r["name"], fontsize=7, color=TEXT2, ha="center")
    ax.set_xlabel("nominal expert FLOPs saved (%)", fontsize=9, color=TEXT2)
    ax.set_ylabel("success rate (%), Wilson 95% CI", fontsize=9, color=TEXT2)
    ax.set_xlim(33, 95)
    ax.set_ylim(top=102)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0, labelsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Threshold sweep: closed-loop success vs expert FLOPs saved\n(pi0.5 LIBERO, 160 paired episodes, eager, GPU1; shaded = 5 pp below 10-step)",
                 fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(HERE / "figs/sweep_sr.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["offline", "report", "srconfigs", "srreport", "build"])
    a = ap.parse_args()
    if a.cmd == "build":
        for c in build():
            print(c["name"], c["family"], f"{c['saved_nominal'] * 100:.1f}%", len(c.get("plan", [])), c.get("max_run"), c.get("reuses_step9"),
                  c.get("guards", {}).get("max_consecutive_reuse", "-"))
    else:
        {"offline": offline, "report": report, "srconfigs": srconfigs, "srreport": srreport}[a.cmd]()
