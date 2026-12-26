"""Stage 7 (user plan 2026-12-04, runs after the stage-6 DSE): where does the reuse gain at <= 50 % come from --
reuse itself, finer decision units, or the sensitivity-based selection rule?

A. Granularity ladder. Selection rule fixed (score / MAC + exact DP + guards); only the decision unit changes.
   U    EfficientVLA-style: compute steps with k mod N == 0, reuse every layer's attn+MLP at the others (N = 2, 3, 5)
   U+   same, step 9 also computed
   P    DiTPA-style: unit = whole step (18 layers x attn+MLP); sens_P re-measured; the guard-feasible set of n steps
        with the smallest summed sens_P (exact enumeration; Euler update kept, unlike S)
   L    unit = (step, layer), attn+MLP together; sens_L re-measured; per-layer exact DP, lambda bisected
   S and M (stage-2 M_10..60: same guards) are drawn alongside.
B. Selection-rule ablation (unit = (step, layer, module) as M)
   M-cos   score = 1 - cos(out_k, out_k-1), mean over the 20 Q3 train calls, / MAC; same DP and guards
   M-rule  no sensitivity: MLP first, step 9 and MLP L0-L1 excluded, larger MAC first (ties: earlier step, lower
           layer), guard kept
   M-attn / M-mlp  only one module type allowed, otherwise M
   Spearman over the 324 cells (k = 1..9): (1 - cos, sens), (rel_in_mod, sens), (rel_in_mod, rel_out); online delta
   (D) is evaluated if the last one is >= 0.6 (stage-2 D runs on the same test calls / noise are reused, delta picked
   per level on train as in stage 2).
C. SR re-check: best 2 of A+B at 40 % and 60 % (test median) plus P_40 / P_60; McNemar vs the stage-3 10-step run,
   Holm over every SR comparison paired with it (stage 3 + stage 5 + this stage).
D. Thor: thor/maps/P_40.json, P_60.json added to thor_list.txt.

Guards for every map built here: steps 0 and 9 computed, no unit reused more than c = 2 steps in a row.
Sensitivities use the stage-2 Q3 protocol (only that unit takes step k-1's output, re-run from step k to the end,
action MSE vs the plain 10-step output, mean over the same 20 train calls). Offline evaluation: 140 test calls,
same noise, per-call action MSE vs the 10-step output (eager, GPU1, batch 10).

    python ladder.py sens          # GPU
    python ladder.py offline A|B   # GPU
    python ladder.py report A|B    # CPU
    python ladder.py thor          # CPU
    python ladder.py srconfigs     # CPU, prints config paths for rollout_eval.py
    python ladder.py srreport      # CPU
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

import analyze as A
import x2core as X

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUTD = RES / "ladder"
CFGD = HERE / "configs_ladder"
LEVELS = [10, 20, 30, 40, 50, 60]
KS = list(range(1, A.STEPS - 1))  # reusable steps 1..8
C = 2
MACM = X.FLOPS["per_layer"]
MODS = X.MODULES
NL = X.N_LAYERS
Q2_BRANCH = {"attn": 2, "mlp": 3}  # Q2 rows: attn branch output = o_proj
Q2_COS, Q2_REL_OUT, Q2_REL_IN_MOD = 0, 1, 2


def q3_calls():
    split = json.loads((RES / "split.json").read_text())
    return [e for e in split["train"] if e["suite"] == "libero_spatial"][:10] + [e for e in split["train"] if e["suite"] == "libero_10"][:10]


def level_of(saved):
    return int(round(saved * 10)) * 10


def max_run(steps):
    run = best = 0
    for k in range(A.STEPS):
        run = run + 1 if k in steps else 0
        best = max(best, run)
    return best


# ---------------------------------------------------------------------------------------------------- sensitivities
def run_sens():
    import torch
    import gpu_gate
    todo = [b for b in A.batches(q3_calls()) if not (A.UNITS / f"q3PL_{A.key(b[0])}.npz").exists()]
    gpu_gate.status(f"stage7 sens P/L: {len(todo)} units (20 train calls, steps 1-8)")
    if not todo:
        return
    gpu_gate.wait_idle("stage7 sens (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    for n, ents in enumerate(todo):
        f = A.UNITS / f"q3PL_{A.key(ents[0])}.npz"
        if gpu_gate.taken(f):
            continue
        gpu_gate.wait_idle(f"stage7 sens unit {n + 1}/{len(todo)}")
        if not gpu_gate.claim(f):  # two workers (GPU0 + GPU1) share the unit list
            continue
        t0 = time.time()
        with torch.inference_mode():
            batch, noise = A.load_batch(ents)
            ps = X.prefix_state(policy, batch)
            store = {}
            X.set_plan(store=store)
            xf, xs = X.denoise(policy, ps, noise.clone(), keep_x=True)
            X.set_plan(active=True)
            base = X.chunk_from_x(xf)

            def run(k, cells):
                X.set_plan(override={c: store[(k - 1, c[1], c[2])] for c in cells})
                xk = X.denoise(policy, ps, xs[k].clone(), start_step=k)
                return X.mse(X.chunk_from_x(xk), base).cpu().numpy()

            sp = np.full((len(ents), A.STEPS), np.nan, np.float32)
            sl = np.full((len(ents), A.STEPS, NL), np.nan, np.float32)
            for k in KS:
                sp[:, k] = run(k, [(k, l, m) for l in range(NL) for m in MODS])
                for l in range(NL):
                    sl[:, k, l] = run(k, [(k, l, m) for m in MODS])
            X.set_plan(active=False)
            del store
        tmp = A.UNITS / f"tmp_q3PL_{A.key(ents[0])}.npz"  # write then rename: the other worker / load_units never see a partial file
        np.savez_compressed(tmp, sens_P=sp, sens_L=sl, keys=np.array([A.key(e) for e in ents]), gpu=np.full(len(ents), gpu_gate.GPU))
        tmp.rename(f)
        gpu_gate.release(f)
        gpu_gate.status(f"stage7 sens unit {n + 1}/{len(todo)} done ({len(ents)} calls, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    gpu_gate.status("stage7 sens P/L: worker DONE")


def cell_tables():
    q3 = A.load_units("q3")
    pl = A.load_units("q3PL")
    assert list(q3["keys"]) == list(pl["keys"]), "P/L sensitivities must use the stage-2 Q3 calls"
    q2 = q3["q2"]  # [n, k, l, sub-module, metric]
    t = {"sens": np.nanmean(q3["sens"], 0), "sens_P": np.nanmean(pl["sens_P"], 0), "sens_L": np.nanmean(pl["sens_L"], 0)}
    for name, mi in (("cos", Q2_COS), ("rel_out", Q2_REL_OUT), ("rel_in_mod", Q2_REL_IN_MOD)):
        t[name] = np.stack([np.nanmean(q2[:, :, :, Q2_BRANCH[m], mi], 0) for m in MODS], -1)  # [k, l, m]
    return t


# ------------------------------------------------------------------------------------------------------------- maps
def _bisect(mk, target):
    """Smallest lambda whose map saves >= target. As in stage 2, a target within 0.5 %p above the guard cap is clipped to
    the cap (60 % -> 59.6 %); farther above it -> None."""
    cap = X.saved_fraction(mk(1e15))
    if cap < target - 0.005:
        return None
    t = min(target, cap) - 1e-9
    lo, hi = 0.0, 1.0
    while X.saved_fraction(mk(hi)) < t:
        hi *= 4
    for _ in range(60):
        mid = (lo + hi) / 2
        if X.saved_fraction(mk(mid)) >= t:
            hi = mid
        else:
            lo = mid
    return mk(hi)


def map_rows(rows, target):
    """rows: [(score {k: s}, mac, cells(k))]. Each row picks its guard-feasible step set by the exact DP of stage 2,
    minimizing sum_k (score_k / scale - lam * mac / MAC_mlp); lam bisected to the target."""
    vals = [s for sc, _, _ in rows for s in sc.values() if np.isfinite(s)]
    scale = float(np.median(vals)) + 1e-30
    ref = MACM["mlp"]

    def mk(lam):
        plan = []
        for sc, mac, cells in rows:
            for k in A._dp_cell({k: sc[k] / scale - lam * mac / ref for k in KS}, C):
                plan += cells(k)
        return plan

    return _bisect(mk, target)


def rows_cell(score, mods=MODS, skip=()):
    return [({k: float(score[k, l, MODS.index(m)]) for k in KS}, MACM[m], (lambda k, l=l, m=m: [(k, l, m)]))
            for l in range(NL) for m in mods if (l, m) not in skip]


def map_P(sens_P, n):
    best = None
    for sub in itertools.combinations(KS, n):
        if max_run(set(sub)) > C:
            continue
        c = sum(float(sens_P[k]) for k in sub)
        if best is None or c < best[0]:
            best = (c, sub)
    return None if best is None else [(k, l, m) for k in best[1] for l in range(NL) for m in MODS]


def map_U(N, plus):
    comp = {k for k in range(A.STEPS) if k % N == 0} | ({A.STEPS - 1} if plus else set())
    return [(k, l, m) for k in range(A.STEPS) if k not in comp for l in range(NL) for m in MODS]


def map_rule(target):
    cand = [(k, l, m) for k in KS for l in range(NL) for m in MODS if not (m == "mlp" and l in (0, 1))]
    cand.sort(key=lambda c: (-MACM[c[2]], c[0], c[1]))
    plan, rows = [], {}
    for c in cand:
        if X.saved_fraction(plan) >= target - 1e-9:
            break
        st = rows.setdefault((c[1], c[2]), set())
        if max_run(st | {c[0]}) > C:
            continue
        st.add(c[0])
        plan.append(c)
    return plan if X.saved_fraction(plan) >= target - 1e-9 else None


def build(part):
    t = cell_tables()
    cfgs = []

    def add(name, family, plan, **kw):
        if plan:
            plan = sorted(set(tuple(c) for c in plan))
            cfgs.append({"name": name, "family": family, "plan": [list(c) for c in plan], "saved_nominal": X.saved_fraction(plan),
                         "steps_touched": sorted({c[0] for c in plan}), "max_run": max(max_run({c[0] for c in plan if (c[1], c[2]) == r})
                                                                                         for r in {(c[1], c[2]) for c in plan}), **kw})

    if part == "A":
        for N in (2, 3, 5):
            add(f"U_N{N}", "U", map_U(N, False), N=N)
            add(f"U+_N{N}", "U+", map_U(N, True), N=N)
        for n in range(1, 7):
            add(f"P_{10 * n}", "P", map_P(t["sens_P"], n), steps_reused=n)
        rows_L = [({k: float(t["sens_L"][k, l]) for k in KS}, MACM["attn"] + MACM["mlp"], (lambda k, l=l: [(k, l, m) for m in MODS]))
                  for l in range(NL)]
        for lv in LEVELS:
            add(f"L_{lv}", "L", map_rows(rows_L, lv / 100))
    else:
        score_cos = 1.0 - t["cos"]
        for lv in LEVELS:
            add(f"M-cos_{lv}", "M-cos", map_rows(rows_cell(score_cos), lv / 100))
            add(f"M-rule_{lv}", "M-rule", map_rule(lv / 100))
            add(f"M-attn_{lv}", "M-attn", map_rows(rows_cell(t["sens"], ("attn",)), lv / 100))
            add(f"M-mlp_{lv}", "M-mlp", map_rows(rows_cell(t["sens"], ("mlp",)), lv / 100))
    # sanity: the generic DP with the stage-2 sensitivity must reproduce the stage-2 M maps
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    same = {lv: sorted(map(tuple, q4[f"M_{lv}"]["plan"])) == sorted(map(tuple, map_rows(rows_cell(t["sens"]), lv / 100)))
            for lv in LEVELS}
    return cfgs, same


def offline(part):
    import gpu_gate
    OUTD.mkdir(parents=True, exist_ok=True)
    cfgs, same = build(part)
    (OUTD / f"configs_{part}.json").write_text(json.dumps(cfgs))
    gpu_gate.status(f"stage7 {part}: {len(cfgs)} configs on 140 test calls ({', '.join(c['name'] for c in cfgs)}); "
                    f"generic DP reproduces stage-2 M maps: {same}")
    split = json.loads((RES / "split.json").read_text())
    # References are re-run inside every unit (same GPU, same batch as the policies): units are split between GPU0 and
    # GPU1, so per-call comparisons against the stage-5 sweep (GPU1 only) would mix GPUs.
    deltas = d_deltas() if part == "B" else None
    A.eval_configs(split["test"], cfgs + ref_configs(), f"ladder{part}", deltas=deltas, stage="stage7")


def ref_configs():
    sw = {c["name"]: c for c in json.loads((RES / "sweep/configs.json").read_text())}
    return [{"name": f"S{s}", "family": "S", "steps": s} for s in range(9, 1, -1)] + [sw[f"M_{lv}"] for lv in LEVELS]


def _delta_choice():
    train = load_eval("q4train_delta")
    trs = {n: float(np.mean([s for _, s in r.values()])) for n, r in train.items() if n.startswith("D_")}
    return trs, {lv: min(trs, key=lambda d: abs(trs[d] - lv / 100)) for lv in LEVELS}


def d_deltas():
    """Exact delta values (stage-2 grid) of the per-level choice, so the in-unit names equal the stage-2 names."""
    _, ch = _delta_choice()
    grid = {f"D_{d:.4g}": float(d) for d in np.geomspace(0.005, 0.5, 16)}
    return sorted({grid[n] for n in ch.values()})


# ----------------------------------------------------------------------------------------------------------- report
def load_eval(tag):
    out = {}
    for f in sorted(A.UNITS.glob(f"{tag}_*.json")):
        d = json.loads(f.read_text())
        for n, v in d["mse"].items():
            r = out.setdefault(n, {})
            for k, x, s in zip(d["keys"], v, d["saved"][n]):
                r[k] = (x, s)
    return out


def stats(v, ref=None):
    v = np.asarray(v)
    srt = np.sort(v)[::-1]
    o = {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90)),
         "top5pct_share": float(srt[: max(1, len(v) // 20)].sum() / max(v.sum(), 1e-30))}
    if ref is not None:
        w = (v < ref).astype(float)
        o["win_vs_M"] = float(w.mean())
        o["win_vs_M_ci95"] = float(1.96 * np.sqrt(w.mean() * (1 - w.mean()) / len(w)))
        o["median_log10_ratio_vs_M"] = float(np.median(np.log10((v + 1e-12) / (ref + 1e-12))))
    return o


def reference(part=None):
    """S9..S2 and the stage-2 M maps (same guards): re-run inside the ladder{part} units when present (same GPU and batch
    as the policies), else from the stage-5 sweep units (same 140 test calls, same noise, GPU1)."""
    sw = load_eval(f"ladder{part}") if part else {}
    if not all(n in sw for n in ("S9", "S2", "M_10", "M_60")):
        sw = load_eval("sweep")
    keys = sorted(next(iter(sw.values())).keys())
    ref = {}
    for n in [f"S{s}" for s in range(9, 1, -1)] + [f"M_{lv}" for lv in LEVELS]:
        fam = "S" if n.startswith("S") else "M"
        ref[n] = {"family": fam, "saved": float(np.mean([sw[n][k][1] for k in keys])), "mse": np.array([sw[n][k][0] for k in keys])}
    return keys, ref


def d_policy(keys):
    """Online delta runs on the test calls (in-unit ladderB runs if present, else stage 2); delta per level = closest mean
    train saving (stage-2 rule)."""
    trs, ch = _delta_choice()
    lb = load_eval("ladderB")
    test = lb if all(n in lb for n in ch.values()) else load_eval("q4test")
    out = {}
    for lv in LEVELS:
        n = ch[lv]
        out[f"D_{lv}"] = {"family": "D", "delta_cfg": n, "delta": float(n[2:]), "train_saved": trs[n],
                          "saved": float(np.mean([test[n][k][1] for k in keys])), "mse": np.array([test[n][k][0] for k in keys])}
    return out


def table(part):
    keys, ref = reference(part)
    cfgs = {c["name"]: c for c in json.loads((OUTD / f"configs_{part}.json").read_text())}
    ev = load_eval(f"ladder{part}")
    pol = {n: {"family": c["family"], "saved": c["saved_nominal"], "mse": np.array([ev[n][k][0] for k in keys])} for n, c in cfgs.items() if n in ev}
    extra = {}
    if part == "B":
        t = cell_tables()
        sl = slice(1, A.STEPS)
        sens, cos, rin, rout = (t[x][sl].ravel() for x in ("sens", "cos", "rel_in_mod", "rel_out"))
        sp = {"(1-cos, sens)": A.spearman(1 - cos, sens), "(rel_in_mod, sens)": A.spearman(rin, sens),
              "(rel_in_mod, rel_out)": A.spearman(rin, rout)}
        extra["spearman_324"] = {k: {"rho": v[0], "n": v[1]} for k, v in sp.items()}
        extra["D_included"] = sp["(rel_in_mod, rel_out)"][0] >= 0.6
        if extra["D_included"]:
            d = d_policy(keys)
            pol.update({n: {k: v for k, v in r.items()} for n, r in d.items()})
            extra["D_choice"] = {n: {k: r[k] for k in ("delta_cfg", "train_saved", "saved")} for n, r in d.items()}
    rows = []
    for n, r in list(pol.items()) + list(ref.items()):
        lv = level_of(r["saved"])
        m = ref.get(f"M_{lv}")
        s = ref.get(f"S{10 - lv // 10}")
        st = stats(r["mse"], None if m is None or n.startswith("M_") else m["mse"])
        if s is not None and not n.startswith("S"):
            st["win_vs_S"] = float((r["mse"] < s["mse"]).mean())
        rows.append({"name": n, "family": r["family"], "saved": r["saved"], "level": lv, **st})
    return rows, extra


def verdict_A(rows):
    by = {(r["family"], r["level"]): r for r in rows}
    out = []
    for lv in LEVELS:
        p, s, l, m = (by.get((f, lv)) for f in ("P", "S", "L", "M"))
        v = {"level": lv}
        if p and s:
            v["P<S"] = p["median"] < s["median"]
            v["P_vs_S"] = f"{p['median']:.2e} vs {s['median']:.2e} (P wins {p.get('win_vs_S', float('nan')) * 100:.0f}% of calls)"
        if m and l and p:
            v["M<L<P"] = m["median"] < l["median"] < p["median"]
            v["M_L_P"] = f"{m['median']:.2e} / {l['median']:.2e} / {p['median']:.2e}"
        out.append(v)
    return out


FAM_STYLE = {"M": ("#257de0", "o", "-"), "S": ("#f47230", "s", "-"), "U": ("#00b894", "^", "-"), "U+": ("#f2a600", "v", "--"),
             "P": ("#ee7fac", "D", "-"), "L": ("#008a17", "P", "-"), "M-cos": ("#6a4ce2", "^", "-"), "M-rule": ("#ec4647", "v", "-"),
             "M-attn": ("#00b894", "<", "--"), "M-mlp": ("#f2a600", ">", "--"), "D": ("#ee7fac", "x", ":")}
FAM_LABEL = {"M": "M (cell, sensitivity)", "S": "S (step reduction)", "U": "U (EfficientVLA-style, k mod N)", "U+": "U+ (U, step 9 computed)",
             "P": "P (whole step, sensitivity)", "L": "L (step x layer, sensitivity)", "M-cos": "M-cos (1 - cos)",
             "M-rule": "M-rule (MLP first, no sensitivity)", "M-attn": "M-attn (attn only)", "M-mlp": "M-mlp (MLP only)",
             "D": "D (online delta)"}


def figure(rows, part, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for fam in order:
        pts = sorted([r for r in rows if r["family"] == fam], key=lambda r: r["saved"])
        if not pts:
            continue
        col, mk, ls = FAM_STYLE[fam]
        ax.plot([r["saved"] * 100 for r in pts], [r["median"] for r in pts], color=col, marker=mk, ls=ls, lw=2, ms=7,
                mec="white", mew=1.2, label=FAM_LABEL[fam], zorder=3 if fam in ("M", "S") else 2)
    ax.set_yscale("log")
    ax.set_xlabel("expert FLOPs saved (%)", fontsize=9, color=TEXT2)
    ax.set_ylabel("median action MSE vs 10-step (log)", fontsize=9, color=TEXT2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0, labelsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    title = {"A": "Granularity ladder: decision unit changes, rule fixed (sensitivity / MAC + DP + guards)",
             "B": "Selection-rule ablation: unit fixed at (step, layer, module)"}[part]
    ax.set_title(f"{title}\n(offline, eager, GPU1/GPU0 units, references re-run per unit; 140 test calls; lower is better)", fontsize=10, color=TEXT, loc="left")
    fig.tight_layout()
    p = HERE / f"figs/ladder_{part}.png"
    fig.savefig(p, dpi=130, facecolor="white")
    return str(p.relative_to(HERE))


def report(part):
    rows, extra = table(part)
    order = ["S", "M", "U", "U+", "P", "L"] if part == "A" else ["S", "M", "M-cos", "M-rule", "M-attn", "M-mlp", "D"]
    out = {"part": part, "conditions": f"offline, eager, {A.gpu_note('ladder' + part)} (S9..S2 / M_10..60 / D re-run in every unit); "
                                       f"sensitivities P/L: {A.gpu_note('q3PL')}; 140 test calls (Spatial 70 + libero_10 70), batch 10, same noise; "
                                       "per-call action MSE (50 x 7, normalized) vs the 10-step output. M = stage-2 maps M_10..60 "
                                       "(same guards: steps 0 and 9 computed, c = 2); win_vs_M = share of calls with lower MSE than M at the same level.",
           "rows": sorted(rows, key=lambda r: (order.index(r["family"]) if r["family"] in order else 99, r["saved"])), **extra}
    if part == "A":
        out["verdict"] = verdict_A(rows)
    out["fig"] = figure(rows, part, order)
    (OUTD / f"report_{part}.json").write_text(json.dumps(out, indent=1))
    for r in out["rows"]:
        print(f"{r['name']:12s} {r['family']:7s} {r['saved'] * 100:5.1f}%  median {r['median']:.2e}  mean {r['mean']:.2e}  "
              f"win vs M {r.get('win_vs_M', float('nan')):.2f}  top5 {r['top5pct_share']:.2f}")
    for k in ("verdict", "spearman_324", "D_included", "D_choice"):
        if k in out:
            print(k, json.dumps(out[k], indent=1))


# ------------------------------------------------------------------------------------------------------------- Thor
def thor():
    cfgs = {c["name"]: c for c in json.loads((OUTD / "configs_A.json").read_text())}
    lst = HERE / "thor/maps/thor_list.txt"
    names = lst.read_text().split()
    for n in ("P_40", "P_60"):
        c = cfgs[n]
        mp = {}
        for k, l, m in c["plan"]:
            mp.setdefault(str(k), {}).setdefault(str(l), []).append(m)
        (HERE / f"thor/maps/{n}.json").write_text(json.dumps({"num_steps": 10, "map": mp, "guards": {"always_compute_steps": [0, 9], "max_consecutive_reuse": 2},
                                                              "name": n, "saved_nominal": c["saved_nominal"], "source": "exp2 stage 7 (Hinton)",
                                                              "steps_reused": c["steps_touched"]}))
        if n not in names:
            names.append(n)
    lst.write_text("\n".join(names) + "\n")
    print("thor maps:", names)


# --------------------------------------------------------------------------------------------------------------- SR
def srconfigs():
    """Per level (40 %, 60 %): the 2 best A+B configs by test median (identical outputs counted once) + P. A config whose
    per-call test outputs equal those of a map that already has a closed-loop run (stage 3 / 5) is not re-run: that run
    is used (at 60 % every guarded policy collapses onto the guard-cap map = M_60)."""
    CFGD.mkdir(exist_ok=True)
    keys, _ = reference("A")
    vecs = {t: {n: tuple(round(r[k][0], 15) for k in keys) for n, r in load_eval(t).items()} for t in ("ladderA", "ladderB")}
    refs = [c["name"] for c in ref_configs()]
    done, plans = set(), {}
    for root in (RES / "stage3", RES / "sweep_sr"):
        for d in (root.iterdir() if root.exists() else []):
            if (d / "episodes.jsonl").exists() and d.name not in ("base10", "dryrun"):
                done.add(d.name)
                cf = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
                if cf.get("plan"):
                    plans[d.name] = frozenset(map(tuple, cf["plan"]))

    def sig(c, v, tag):
        """Identity of a config's outputs. Units may run on GPU0 or GPU1, so outputs are only compared inside one unit
        (against the in-unit references S9..S2 / M_10..60); maps are compared by their cell set."""
        for rn in refs:
            if vecs[tag].get(rn) == v:
                return rn
        if c.get("plan"):
            ps = frozenset(map(tuple, c["plan"]))
            return next((rn for rn, rp in plans.items() if rp == ps), ps)
        return (tag, v)

    cand = {}
    for part in ("A", "B"):
        tag = f"ladder{part}"
        cfgs = {c["name"]: c for c in json.loads((OUTD / f"configs_{part}.json").read_text())}
        rep = json.loads((OUTD / f"report_{part}.json").read_text())
        for r in rep["rows"]:
            if r["family"] in ("S", "M") or r["level"] not in (40, 60):
                continue
            if r["family"] == "D":
                dc = rep["D_choice"][r["name"]]["delta_cfg"]
                c = {"name": r["name"], "family": "D", "delta": float(dc[2:])}
                v = vecs[tag].get(dc)
            else:
                c = cfgs[r["name"]]
                v = vecs[tag].get(r["name"])
            cand[r["name"]] = (r, c, sig(c, v, tag))
    order, why, same_as = [], {}, {}
    for lv in (40, 60):
        pool = sorted([x for x in cand.values() if x[0]["level"] == lv], key=lambda x: (x[0]["median"], x[0]["mean"]))
        picked, seen = [], []
        for r, c, v in pool:
            if v in seen:
                continue  # identical outputs under another name (e.g. U+_N3 == U_N3)
            picked.append(r["name"])
            seen.append(v)
            if len(picked) == 2:
                break
        if f"P_{lv}" in cand and f"P_{lv}" not in picked:
            picked.append(f"P_{lv}")
        for n in picked:
            if isinstance(cand[n][2], str) and cand[n][2] in done:
                same_as[n] = cand[n][2]
        why[lv] = {"ranked_by_test_median": [(x[0]["name"], x[0]["median"]) for x in pool], "chosen": picked,
                   "same_outputs_as_existing_run": {n: same_as[n] for n in picked if n in same_as}}
        order += [n for n in picked if n not in order]
    run = [n for n in order if n not in same_as]
    for n in run:
        (CFGD / f"{n}.json").write_text(json.dumps(cand[n][1]))
    (CFGD / "selection.json").write_text(json.dumps({"rule": "per level (40 %, 60 %): the 2 configs of A+B with the lowest test median MSE "
                                                             "(identical outputs counted once) + P; a config with the same per-call test outputs as an "
                                                             "already evaluated map reuses that closed-loop run", "levels": why, "order": order,
                                                     "same_as": same_as, "run": run}, indent=1))
    print(" ".join(str(CFGD / f"{n}.json") for n in run))


def _jl(f):
    return {(r["suite"], r["task"], r["init"]): r for r in (json.loads(l) for l in Path(f).read_text().splitlines() if l.strip())} if Path(f).exists() else {}


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        adj[i] = run
    return adj


def srreport():
    from sweep import mcnemar_p
    base = _jl(RES / "stage3/base10/episodes.jsonl")
    nb = sum(r["success"] for r in base.values())
    sel = json.loads((CFGD / "selection.json").read_text()) if (CFGD / "selection.json").exists() else {"order": []}
    runs = []
    g0b = _jl(RES / "ladder_sr/base10_gpu0/episodes.jsonl")  # 10-step on GPU0: same-GPU pairing for GPU0 runs (extra, outside Holm)
    for root, src in ((RES / "stage3", "stage 3"), (RES / "sweep_sr", "stage 5"), (RES / "ladder_sr", "stage 7"), (RES / "dse_sr", "stage 6 DSE")):
        if not root.exists():
            continue
        for d in sorted(p for p in root.iterdir() if (p / "episodes.jsonl").exists() and not p.name.startswith("base10") and p.name != "dryrun"):
            e = _jl(d / "episodes.jsonl")
            if set(e) != set(base):
                runs.append({"name": d.name, "source": src, "status": f"incomplete ({len(e)}/{len(base)})"})
                continue
            b = sum(1 for k in e if base[k]["success"] and not e[k]["success"])
            c = sum(1 for k in e if not base[k]["success"] and e[k]["success"])
            ks = sum(r["success"] for r in e.values())
            cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
            runs.append({"name": d.name, "source": src, "gpu": cfg.get("gpu_state_at_start", {}).get("gpu", 1),
                         "saved_nominal": cfg.get("saved_nominal"), "success": ks, "n": len(e),
                         "drop_pp": (nb - ks) / len(e) * 100, "base_ok_cfg_fail": b, "base_fail_cfg_ok": c, "mcnemar_p": mcnemar_p(b, c)})
            if runs[-1]["gpu"] == 0 and set(g0b) == set(e):
                b0 = sum(1 for k in e if g0b[k]["success"] and not e[k]["success"])
                c0 = sum(1 for k in e if not g0b[k]["success"] and e[k]["success"])
                runs[-1]["vs_base10_gpu0"] = {"base_success": sum(r["success"] for r in g0b.values()), "base_ok_cfg_fail": b0,
                                              "base_fail_cfg_ok": c0, "mcnemar_p": mcnemar_p(b0, c0)}
    done = [r for r in runs if "mcnemar_p" in r]
    for r, a in zip(done, holm([r["mcnemar_p"] for r in done])):
        r["p_holm"] = a
        r["pass"] = r["drop_pp"] <= 5.0 and not (r["base_ok_cfg_fail"] > r["base_fail_cfg_ok"] and r["mcnemar_p"] < 0.05)
        r["pass_holm"] = r["drop_pp"] <= 5.0 and not (r["base_ok_cfg_fail"] > r["base_fail_cfg_ok"] and a < 0.05)
    # GPU check: the 10-step baseline re-run on GPU0 (shared with sbkim's jobs) vs the stage-3 GPU1 baseline, outside Holm
    gchk = None
    g0 = RES / "ladder_sr/base10_gpu0/episodes.jsonl"
    if g0.exists():
        e = _jl(g0)
        if set(e) == set(base):
            b = sum(1 for k in e if base[k]["success"] and not e[k]["success"])
            c = sum(1 for k in e if not base[k]["success"] and e[k]["success"])
            gchk = {"success": sum(r["success"] for r in e.values()), "n": len(e), "gpu1_ok_gpu0_fail": b, "gpu1_fail_gpu0_ok": c,
                    "mcnemar_p": mcnemar_p(b, c), "same_outcome": sum(1 for k in e if base[k]["success"] == e[k]["success"])}
        else:
            gchk = {"status": f"incomplete ({len(e)}/{len(base)})"}
    out = {"gpu_check_base10_gpu0": gchk,
           "conditions": "closed loop, eager, GPU per run in 'gpu' (1 = RTX PRO 5000; 0 = RTX PRO 6000 Max-Q shared with other users' jobs, "
                         "10 GiB allocator cap; see gpu_check_base10_gpu0), 160 episodes (Spatial 10 tasks x init 0-9 + libero_10 tasks 0/8/9 x init 0-19), "
                         "paired with the stage-3 10-step run (same seed and noise per episode); two-sided exact McNemar; Holm over every "
                         f"comparison listed ({len(done)})", "base10": {"success": nb, "n": len(base)}, "stage7_order": sel["order"],
           "stage7_same_as_existing": sel.get("same_as", {}), "runs": runs}
    (OUTD / "sr_report.json").write_text(json.dumps(out, indent=1))
    for r in runs:
        print(r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sens", "offline", "report", "thor", "srconfigs", "srreport", "build"])
    ap.add_argument("part", nargs="?", choices=["A", "B"])
    a = ap.parse_args()
    if a.cmd == "sens":
        run_sens()
    elif a.cmd == "offline":
        offline(a.part)
    elif a.cmd == "report":
        report(a.part)
    elif a.cmd == "build":
        cfgs, same = build(a.part)
        for c in cfgs:
            print(f"{c['name']:12s} {c['family']:7s} {c['saved_nominal'] * 100:5.1f}%  cells {len(c['plan']):3d}  steps {c['steps_touched']}  max_run {c['max_run']}")
        print("generic DP == stage-2 M maps:", same)
    else:
        {"thor": thor, "srconfigs": srconfigs, "srreport": srreport}[a.cmd]()
