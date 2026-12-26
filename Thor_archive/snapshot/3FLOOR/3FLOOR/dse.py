"""Stage 6: two-parameter DSE (user request 2026-12-04): number of Euler steps N (2..10) x module reuse inside the
N-step schedule. Total saving vs the 10-step expert:  s = 1 - (N * MAC_step - reused MACs) / (10 * MAC_step).

- Reuse inside N steps uses the stage-5 Mg rule: reuse (k, l, m) iff sens_N[k, l, m] / MAC[m] < lambda, step 0 always
  computed, the smallest consecutive-reuse limit c that reaches the target, exact per-(layer, module) DP, lambda bisected.
- sens_N = Q3 single-cell sensitivity re-measured ON THE N-STEP SCHEDULE (same 20 train calls as stage 2; action MSE
  increase vs the plain N-step output when only that cell reuses the previous step's output).
- Grid: total saving targets 10, 12.5, ..., 85 %; for each target every N whose step reduction alone does not exceed it
  and whose reuse cap reaches it; plus the pure step counts N = 10..2.
- Selection on TRAIN calls (140), reported on TEST calls (140), both vs the 10-step output with the same noise:
  frontier(target) = config with the lowest train median MSE (tie: lower train mean).

    python dse.py q3       # GPU: sens_N for N = 2..9 (N = 10 is stage 2's Q3)
    python dse.py eval     # GPU: all grid configs on train + test calls
    python dse.py report   # CPU: tables + figures
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import analyze as A
import x2core as X

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUTD = RES / "dse"
TARGETS = [round(0.10 + 0.025 * i, 4) for i in range(31)]  # 10 .. 85 %
NS = list(range(10, 1, -1))
PER_STEP = None


def per_step():
    return X.FLOPS["per_step"]


# ------------------------------------------------------------------------------------------------------ sensitivity
def sens_for(N):
    if N == 10:
        return np.nanmean(A.load_units("q3")["sens"], 0)
    f = sorted(A.UNITS.glob(f"q3N{N}_*.npz"))
    if not f:
        raise FileNotFoundError(f"run `python dse.py q3` first (N={N})")
    return np.nanmean(np.concatenate([np.load(x)["sens"] for x in f]), 0)


def run_q3():
    import torch
    import gpu_gate
    split = json.loads((RES / "split.json").read_text())
    q3 = [e for e in split["train"] if e["suite"] == "libero_spatial"][:10] + [e for e in split["train"] if e["suite"] == "libero_10"][:10]
    todo = [(N, b) for N in range(9, 1, -1) for b in A.batches(q3) if not (A.UNITS / f"q3N{N}_{A.key(b[0])}.npz").exists()]
    gpu_gate.status(f"stage6 DSE q3: {len(todo)} units (N = 9..2, 20 train calls)")
    if not todo:
        return
    gpu_gate.wait_idle("stage6 DSE q3 (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    for n, (N, ents) in enumerate(todo):
        gpu_gate.wait_idle(f"stage6 DSE q3 unit {n + 1}/{len(todo)}")
        t0 = time.time()
        with torch.inference_mode():
            batch, noise = A.load_batch(ents)
            ps = X.prefix_state(policy, batch)
            store = {}
            X.set_plan(store=store)
            xf, xs = X.denoise(policy, ps, noise.clone(), num_steps=N, keep_x=True)
            X.set_plan(active=True)
            base = X.chunk_from_x(xf)
            sens = np.full((len(ents), N, X.N_LAYERS, len(X.MODULES)), np.nan, np.float32)
            for k in range(1, N):
                for l in range(X.N_LAYERS):
                    for m in X.MODULES:
                        X.set_plan(override={(k, l, m): store[(k - 1, l, m)]})
                        xk = X.denoise(policy, ps, xs[k].clone(), start_step=k, num_steps=N)
                        sens[:, k, l, X.MODULES.index(m)] = X.mse(X.chunk_from_x(xk), base).cpu().numpy()
            X.set_plan(active=False)
            del store
        np.savez_compressed(A.UNITS / f"q3N{N}_{A.key(ents[0])}.npz", sens=sens, keys=np.array([A.key(e) for e in ents]))
        gpu_gate.status(f"stage6 DSE q3 unit {n + 1}/{len(todo)} done (N={N}, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    gpu_gate.status("stage6 DSE q3: DONE")


# ------------------------------------------------------------------------------------------------------------- maps
def _dp(costs, N, c):
    best = {0: (0.0, [])}
    for k in range(1, N):
        nxt = {}
        for run, (v, sel) in best.items():
            for r2, v2, s2 in ((0, v, sel), (run + 1, v + costs[k], sel + [k])):
                if c is not None and r2 > c:
                    continue
                if r2 not in nxt or v2 < nxt[r2][0]:
                    nxt[r2] = (v2, s2)
        best = nxt
    return min(best.values(), key=lambda t: t[0])[1]


def total_saving(N, plan):
    return 1 - (N * per_step() - sum(X.FLOPS["per_layer"][m] for (_, _, m) in plan)) / (10 * per_step())


def build_map(N, sens, target, c):
    ref = X.FLOPS["per_layer"]["mlp"]
    scale = np.nanmedian(sens[1:]) + 1e-30

    def mk(lam):
        plan = []
        for l in range(X.N_LAYERS):
            for mi, m in enumerate(X.MODULES):
                costs = {k: float(sens[k, l, mi]) / scale - lam * X.FLOPS["per_layer"][m] / ref for k in range(1, N)}
                plan += [(k, l, m) for k in _dp(costs, N, c)]
        return plan

    cap_plan = mk(1e15)
    if total_saving(N, cap_plan) < target - 1e-9:
        return None
    lo, hi = 0.0, 1.0
    while total_saving(N, mk(hi)) < target - 1e-9:
        hi *= 4
    for _ in range(50):
        mid = (lo + hi) / 2
        if total_saving(N, mk(mid)) >= target - 1e-9:
            hi = mid
        else:
            lo = mid
    return mk(hi)


def build():
    cfgs = []
    for N in NS + [1]:  # N = 1 (90 %) only as the step-reduction reference (no reuse possible)
        cfgs.append({"name": f"N{N}_pure", "N": N, "plan": [], "run_limit": None, "target": 1 - N / 10})
    for N in NS:
        sens = sens_for(N)
        for t in TARGETS:
            if t <= 1 - N / 10 + 1e-9:
                continue
            for c in [2, 3, 4, None]:
                if c is not None and c >= N - 1:
                    c = None
                plan = build_map(N, sens, t, c)
                if plan is not None:
                    break
            if plan is None:
                continue
            cfgs.append({"name": f"N{N}_s{int(round(t * 1000)):03d}", "N": N, "plan": [list(x) for x in plan], "run_limit": c, "target": t})
    for c in cfgs:
        c["saved_total"] = total_saving(c["N"], [tuple(x) for x in c["plan"]])
        c["reuse_within_N"] = (sum(X.FLOPS["per_layer"][m] for (_, _, m) in c["plan"]) / (c["N"] * per_step())) if c["plan"] else 0.0
    return cfgs


# ------------------------------------------------------------------------------------------------------------- eval
def run_eval():
    import torch
    import gpu_gate
    OUTD.mkdir(parents=True, exist_ok=True)
    cfgs = build()
    (OUTD / "configs.json").write_text(json.dumps(cfgs))
    split = json.loads((RES / "split.json").read_text())
    units = [("train", b) for b in A.batches(split["train"])] + [("test", b) for b in A.batches(split["test"])]
    todo = [(sp, b) for sp, b in units if not (A.UNITS / f"dse_{sp}_{A.key(b[0])}.json").exists()]
    gpu_gate.status(f"stage6 DSE eval: {len(cfgs)} configs x {len(todo)} units (train + test, 10 calls each)")
    if not todo:
        return
    gpu_gate.wait_idle("stage6 DSE eval (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    for n, (sp, ents) in enumerate(todo):
        f = A.UNITS / f"dse_{sp}_{A.key(ents[0])}.json"
        if gpu_gate.taken(f):
            continue
        gpu_gate.wait_idle(f"stage6 DSE eval unit {n + 1}/{len(todo)}")
        if not gpu_gate.claim(f):  # two workers (GPU0 + GPU1) share the unit list
            continue
        t0 = time.time()
        res = {"keys": [A.key(e) for e in ents], "suite": [e["suite"] for e in ents], "mse": {}, "gpu": gpu_gate.GPU}
        with torch.inference_mode():
            batch, noise = A.load_batch(ents)
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
            for c in cfgs:
                X.set_plan(plan=[tuple(x) for x in c["plan"]]) if c["plan"] else X.set_plan(active=True)
                out = X.denoise(policy, ps, noise.clone(), num_steps=c["N"])
                res["mse"][c["name"]] = X.mse(X.chunk_from_x(out), base).cpu().tolist()
            X.set_plan(active=False)
        f.write_text(json.dumps(res))
        gpu_gate.release(f)
        gpu_gate.status(f"stage6 DSE eval unit {n + 1}/{len(todo)} done ({sp}, {len(cfgs)} cfgs, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    gpu_gate.status("stage6 DSE eval: worker DONE")


# ----------------------------------------------------------------------------------------------------------- report
def load(sp):
    mse = {}
    for f in sorted(A.UNITS.glob(f"dse_{sp}_*.json")):
        for n, v in json.loads(f.read_text())["mse"].items():
            mse.setdefault(n, []).extend(v)
    return {n: np.asarray(v) for n, v in mse.items()}


def top5(v):
    """Share of the total error carried by the worst 5 % of calls."""
    srt = np.sort(np.asarray(v))[::-1]
    return float(srt[: max(1, len(srt) // 20)].sum() / max(srt.sum(), 1e-30))


def report():
    cfgs = {c["name"]: c for c in json.loads((OUTD / "configs.json").read_text())}
    tr, te = load("train"), load("test")
    rows = []
    for n, c in cfgs.items():
        if n not in te:
            continue
        rows.append({"name": n, "N": c["N"], "run_limit": c["run_limit"], "target": c["target"], "saved_total": c["saved_total"],
                     "reuse_within_N": c["reuse_within_N"], "cells": len(c["plan"]),
                     "train_median": float(np.median(tr[n])), "train_mean": float(tr[n].mean()),
                     "test_median": float(np.median(te[n])), "test_mean": float(te[n].mean()), "test_p90": float(np.percentile(te[n], 90))})
    by = {r["name"]: r for r in rows}
    front = []
    for t in sorted({round(t, 4) for t in ({r["target"] for r in rows} | set(TARGETS))}):
        if t < 0.0999:
            continue
        cand = [r for r in rows if r["saved_total"] >= t - 1e-9 and r["saved_total"] <= t + 0.0249]
        if not cand:
            continue
        best = min(cand, key=lambda r: (round(r["train_median"], 12), r["train_mean"]))
        pure = [r for r in cand if r["cells"] == 0]
        r10 = [r for r in cand if r["N"] == 10]
        front.append({"target": t, "best": best["name"], "N": best["N"], "reuse_within_N": best["reuse_within_N"],
                      "saved_total": best["saved_total"], "test_median": best["test_median"], "test_mean": best["test_mean"],
                      "pure_steps_here": pure[0]["name"] if pure else None,
                      "reuse_only_N10": min(r10, key=lambda r: r["train_median"])["name"] if r10 else None})
    # step-reduction-only reference at each target: the pure N with saving >= target and closest (ceil to 10 % grid)
    for f in front:
        Np = int(np.floor(10 * (1 - f["target"]) + 1e-9))
        f["step_only_ref"] = f"N{Np}_pure" if Np >= 1 and f"N{Np}_pure" in by else None
        if f["step_only_ref"]:
            f["step_only_ref_test_median"] = by[f["step_only_ref"]]["test_median"]
            f["step_only_ref_saved"] = by[f["step_only_ref"]]["saved_total"]
        if f["reuse_only_N10"]:
            f["reuse_only_test_median"] = by[f["reuse_only_N10"]]["test_median"]
        # per-call view (same 140 test calls, same unit = same GPU per call): win rate and tail concentration
        b = te[f["best"]]
        f["test_top5pct_share"] = top5(b)
        if f["step_only_ref"]:
            s_ = te[f["step_only_ref"]]
            f["win_vs_step"] = float(np.mean(b < s_))
            f["step_only_ref_test_mean"] = float(s_.mean())
            f["step_only_ref_top5pct_share"] = top5(s_)
        if f["reuse_only_N10"] and f["reuse_only_N10"] != f["best"]:
            f["win_vs_reuse_only"] = float(np.mean(b < te[f["reuse_only_N10"]]))
    out = {"conditions": f"offline, eager, {A.gpu_note('dse')}; selection on 140 train calls, reported on 140 test calls; per-call action MSE "
                         "(50 x 7, normalized) vs the 10-step output with the same noise",
           "rule": "frontier(target) = lowest train median among configs with total saving in [target, target + 2.5 %)",
           "rows": sorted(rows, key=lambda r: (r["N"], r["saved_total"])), "frontier": front}
    (OUTD / "report.json").write_text(json.dumps(out, indent=1))
    figures(rows, front)
    for f in front:
        print(f"{f['target'] * 100:5.1f}%  best {f['best']:12s} (N={f['N']}, reuse {f['reuse_within_N'] * 100:4.1f}% of N-step)  test median {f['test_median']:.2e}"
              f"  | step-only {f.get('step_only_ref')} {f.get('step_only_ref_test_median', float('nan')):.2e}"
              f"  | reuse-only {f.get('reuse_only_N10')} {f.get('reuse_only_test_median', float('nan')):.2e}")


def figures(rows, front):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    # left: design space, colour = test median MSE (sequential single hue: blues, light -> dark = worse)
    ax = axes[0]
    rows = [r for r in rows if r["saved_total"] > 0]  # drop the 10-step reference itself (MSE 0)
    xs = [r["N"] for r in rows]
    ys = [r["saved_total"] * 100 for r in rows]
    cs = [max(r["test_median"], 1e-7) for r in rows]
    sc = ax.scatter(xs, ys, c=cs, cmap="Blues", norm=LogNorm(vmin=min(cs), vmax=max(cs)), s=70, edgecolors="white", linewidths=1.5, zorder=2)
    fx = [f["N"] for f in front]
    fy = [f["saved_total"] * 100 for f in front]
    ax.plot(fx, fy, "o", ms=12, mfc="none", mec="#f47230", mew=2, zorder=3, label="selected (lowest train median) per target")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("test median action MSE (log)", fontsize=9, color=TEXT2)
    cb.ax.tick_params(labelsize=8, colors=TEXT2)
    ax.set_xlabel("Euler steps N (step reduction)", fontsize=9, color=TEXT2)
    ax.set_ylabel("total expert FLOPs saved (%)", fontsize=9, color=TEXT2)
    ax.set_xticks(range(10, 0, -1))
    ax.invert_xaxis()
    ax.set_title("Design space: steps x module reuse (each dot = one config)", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    # right: frontier vs single-knob families
    ax = axes[1]
    pure = sorted([r for r in rows if r["cells"] == 0], key=lambda r: r["saved_total"])
    r10 = sorted([r for r in rows if r["N"] == 10 and r["cells"] > 0], key=lambda r: r["saved_total"])
    ax.plot([r["saved_total"] * 100 for r in pure], [r["test_median"] for r in pure], "-o", color="#f47230", lw=2, ms=7, mec="white", mew=1.5, label="step reduction only")
    ax.plot([r["saved_total"] * 100 for r in r10], [r["test_median"] for r in r10], "-o", color="#00b894", lw=2, ms=5, mec="white", mew=1, label="reuse only (N = 10)")
    same = max((f["saved_total"] for f in front if f["N"] == 10 and all(g["N"] == 10 for g in front if g["saved_total"] <= f["saved_total"])), default=None)
    lab = "DSE: best (N, reuse) per target" + (f"\n(= reuse only up to {same * 100:.1f} %)" if same else "")
    ax.plot(fy, [f["test_median"] for f in front], "-o", color="#257de0", lw=2.5, ms=7, mec="white", mew=1.5, label=lab, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("total expert FLOPs saved (%)", fontsize=9, color=TEXT2)
    ax.set_title("Test median action MSE (selected on train calls)", fontsize=10, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for a in axes:
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=TEXT2, length=0, labelsize=9)
    fig.suptitle("Two-knob DSE for the pi0.5 action expert (offline, eager, GPU1/GPU0 units; 140 train calls select, 140 test calls report)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    (HERE / "figs").mkdir(exist_ok=True)
    fig.savefig(HERE / "figs/dse.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["q3", "eval", "report", "build"])
    a = ap.parse_args()
    if a.cmd == "build":
        cf = build()
        print(len(cf), "configs")
        for c in cf:
            print(c["name"], f"{c['saved_total'] * 100:.1f}%", c["run_limit"], len(c["plan"]))
    else:
        {"q3": run_q3, "eval": run_eval, "report": report}[a.cmd]()
