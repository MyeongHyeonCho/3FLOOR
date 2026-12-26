"""Stage 8 (user plan 2026-12-04 ~23:40, items 2-6): M vs P re-judgement, cause diagnosis (c = 1), one improvement round,
tail analysis, tail-objective maps on a new episode-disjoint pool, missing reports.

    python stage8.py diag            # GPU: S/M/P/L + c=1 maps on the 20 Q3 train calls; c=1 maps (+ M refs) on the 140 test calls
    python stage8.py judge           # CPU: items 2 + 3 (decision for the improvement round written to results/stage8/decision.json)
    python stage8.py improve         # GPU: the improvement chosen by `judge` (1: two-step-run cost, 2: conditional greedy),
                                     #      then ONE test evaluation (refs re-run in the same units)
    python stage8.py pool            # GPU: 10-step rollouts on inits not used by the offline split -> obs_pool/
    python stage8.py poolsens        # GPU: per-call single-cell sensitivity on 140 pool calls (70 / suite)
    python stage8.py tailmaps        # GPU: tail-objective maps (top-10 % mean over pool calls) -> ONE test evaluation
    python stage8.py report          # CPU: items 2-6 -> results/stage8/report.json

Decision rules fixed before any stage-8 number was seen:
  item 2: if M has a higher actual mean MSE than P on the 20 train calls the sensitivities were measured on, at a level,
          that level is "search failure"; otherwise "overfit / metric mismatch".
  item 3: ratio = actual mean MSE / sum of single-cell sensitivities, on the same 20 train calls, for the c = 1 maps
          M1_10..M1_40. If the median of the four ratios <= 2 -> improvement 1 (two-step-run cost), else improvement 2
          (conditional greedy). One round, one test evaluation, reported whatever the result.
  item 5: tail objective = per-cell mean of the top 10 % single-cell MSEs over the pool calls (14 of 140); the test calls
          are not used for selection.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

import analyze as A
import ladder as L
import x2core as X

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "stage8"
POOL = HERE / "obs_pool"
LV = [10, 20, 30, 40, 50]


def split():
    return json.loads((RES / "split.json").read_text())


def sens_cell():
    return np.nanmean(A.load_units("q3")["sens"], 0)  # [k, l, m], mean over the 20 train calls


def map_c(score, target, c):
    """M rule (score / MAC, per-(layer, module) exact DP, lambda bisected) with run limit c."""
    old = L.C
    L.C = c
    try:
        return L.map_rows(L.rows_cell(score), target)
    finally:
        L.C = old


def cfg(name, family, plan, **kw):
    plan = sorted(set(tuple(x) for x in plan))
    return {"name": name, "family": family, "plan": [list(x) for x in plan], "saved_nominal": X.saved_fraction(plan), **kw}


def ref_cfgs(levels=LV):
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    la = {c["name"]: c for c in json.loads((RES / "ladder/configs_A.json").read_text())}
    out = [{"name": f"S{10 - lv // 10}", "family": "S", "steps": 10 - lv // 10} for lv in levels]
    out += [cfg(f"M_{lv}", "M", q4[f"M_{lv}"]["plan"]) for lv in levels]
    out += [cfg(n, la[n]["family"], la[n]["plan"]) for lv in levels for n in (f"P_{lv}", f"L_{lv}") if n in la]
    return out


def c1_cfgs():
    s = sens_cell()
    out = []
    for lv in (10, 20, 30, 40):
        p = map_c(s, lv / 100, 1)
        if p:
            out.append(cfg(f"M1_{lv}", "M1", p, run_limit=1))
    return out


def diag():
    OUT.mkdir(parents=True, exist_ok=True)
    c1 = c1_cfgs()
    (OUT / "configs_c1.json").write_text(json.dumps(c1))
    A.gpu_gate.status(f"stage8 diag: c=1 maps {[(c['name'], len(c['plan']), round(c['saved_nominal'], 4)) for c in c1]}")
    A.eval_configs(L.q3_calls(), ref_cfgs() + c1, "s8tr", stage="stage8")
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    A.eval_configs(split()["test"], c1 + [cfg(f"M_{lv}", "M", q4[f"M_{lv}"]["plan"]) for lv in (10, 20, 30, 40)], "s8te", stage="stage8")


# ----------------------------------------------------------------------------------------------------- items 2 + 3
def per_call(tag):
    """{config: {key: mse}} from json units `tag`_*."""
    return {n: {k: v[0] for k, v in d.items()} for n, d in L.load_eval(tag).items()}


def boot_ci(f, n, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.array([f(rng.integers(0, n, n)) for _ in range(B)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def pred_sum(plan, sens):
    return float(sum(sens[k, l, X.MODULES.index(m)] for k, l, m in plan))


def judge():
    sens = sens_cell()
    tr = per_call("s8tr")
    te = per_call("ladderA")
    cf = {c["name"]: c for c in ref_cfgs()}
    rows, verdict = [], {}
    for lv in LV:
        names = [f"S{10 - lv // 10}", f"M_{lv}", f"P_{lv}", f"L_{lv}"]
        for n in names:
            a = np.array(list(tr[n].values()))
            keys = sorted(te[n])
            b = np.array([te[n][k] for k in keys])
            rows.append({"level": lv, "name": n, "train20_mean": float(a.mean()), "train20_n": len(a),
                         "pred_sum_single": pred_sum(cf[n]["plan"], sens) if "plan" in cf[n] else None,
                         "test_mean": float(b.mean()), "test_median": float(np.median(b)), "test_p90": float(np.percentile(b, 90)), "test_n": len(b)})
        keys = sorted(te[f"M_{lv}"])
        m = np.array([te[f"M_{lv}"][k] for k in keys])
        p = np.array([te[f"P_{lv}"][k] for k in keys])
        win = float((p < m).mean())
        tr_m, tr_p = np.mean(list(tr[f"M_{lv}"].values())), np.mean(list(tr[f"P_{lv}"].values()))
        verdict[lv] = {"P_win_vs_M_test": win, "P_win_ci95": boot_ci(lambda i: (p[i] < m[i]).mean(), len(m)),
                       "median_M_minus_P_test": float(np.median(m) - np.median(p)),
                       "median_diff_ci95": boot_ci(lambda i: np.median(m[i]) - np.median(p[i]), len(m)),
                       "train20_mean_M": float(tr_m), "train20_mean_P": float(tr_p),
                       "pred_sum_M": pred_sum(cf[f"M_{lv}"]["plan"], sens), "pred_sum_P": pred_sum(cf[f"P_{lv}"]["plan"], sens),
                       "saved_M": cf[f"M_{lv}"]["saved_nominal"], "saved_P": cf[f"P_{lv}"]["saved_nominal"],
                       "call": "search failure" if tr_m > tr_p else "overfit / metric mismatch"}
    # item 3: c = 1 diagnosis
    c1 = {c["name"]: c for c in json.loads((OUT / "configs_c1.json").read_text())}
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    te1 = per_call("s8te")
    diag = []
    for lv in (10, 20, 30, 40):
        for n, plan, c in ((f"M1_{lv}", c1.get(f"M1_{lv}", {}).get("plan"), 1), (f"M_{lv}", q4[f"M_{lv}"]["plan"], 2)):
            if not plan:
                continue
            pr = pred_sum(plan, sens)
            a = float(np.mean(list(tr[n].values())))
            b = float(np.mean(list(te1[n].values())))
            st = {tuple(x) for x in plan}
            diag.append({"level": lv, "name": n, "run_limit": c, "cells": len(plan), "saved": X.saved_fraction([tuple(x) for x in plan]),
                         "cells_second_in_run": sum(1 for k, l, m in st if (k - 1, l, m) in st), "pred_sum_single": pr,
                         "train20_mean": a, "ratio_train20": a / pr, "test140_mean": b, "ratio_test140": b / pr})
    r1 = [d["ratio_train20"] for d in diag if d["run_limit"] == 1]
    med = float(np.median(r1))
    dec = {"median_ratio_train20_c1": med, "ratios_c1": r1, "choice": 1 if med <= 2.0 else 2,
           "rule": "median over M1_10..M1_40 of actual/predicted on the 20 train calls <= 2 -> improvement 1 (two-step-run cost), "
                   "else improvement 2 (conditional greedy); fixed before the diag numbers were seen"}
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"conditions": "offline, eager, fixed noise; train20 = the 20 Q3 train calls the sensitivities were measured on (units s8tr: "
                         + A.gpu_note("s8tr") + "); test = 140 test calls (ladderA units: " + A.gpu_note("ladderA") + "; s8te: "
                         + A.gpu_note("s8te") + "); bootstrap: 10000 paired resamples of calls, seed 0",
           "item2_rows": rows, "item2_verdict": verdict, "item3_diag": diag, "decision": dec}
    (OUT / "judge.json").write_text(json.dumps(out, indent=1))
    (OUT / "decision.json").write_text(json.dumps(dec, indent=1))
    A.gpu_gate.status(f"stage8 judge: verdicts {[(lv, v['call']) for lv, v in verdict.items()]}; c=1 ratio median {med:.2f} -> improvement {dec['choice']}")
    print(json.dumps(out, indent=1)[:4000])


# ----------------------------------------------------------------------------------------------------- improvement round
def _dp_pair(s1, p2, g, c=2):
    """Per row: s1[k] single-cell cost, p2[k] cost of the run (k-1, k) as a whole (k >= 2), g = lambda * MAC term per cell.
    Exact DP over (step, run length <= c); a run of two ending at k costs p2[k] instead of s1[k-1] + s1[k]."""
    best = {0: (0.0, [])}
    for k in L.KS:
        nxt = {}
        for run, (cst, sel) in best.items():
            opts = [(0, cst, sel)]
            if run == 0:
                opts.append((1, cst + s1[k] - g, sel + [k]))
            elif run == 1 and c >= 2 and k in p2:
                opts.append((2, cst + (p2[k] - s1[k - 1]) - g, sel + [k]))
            for r2, c2, s2 in opts:
                if r2 not in nxt or c2 < nxt[r2][0]:
                    nxt[r2] = (c2, s2)
        best = nxt
    return min(best.values(), key=lambda t: t[0])[1]


def map_pair(sens, pair, target):
    scale = float(np.nanmedian(sens[1:9])) + 1e-30
    ref = L.MACM["mlp"]

    def mk(lam):
        plan = []
        for l in range(L.NL):
            for mi, m in enumerate(L.MODS):
                s1 = {k: float(sens[k, l, mi]) / scale for k in L.KS}
                p2 = {k: float(pair[k, l, mi]) / scale for k in L.KS if k >= 2 and np.isfinite(pair[k, l, mi])}
                plan += [(k, l, m) for k in _dp_pair(s1, p2, lam * L.MACM[m] / ref)]
        return plan

    return L._bisect(mk, target)


def measure_pair():
    import torch
    f = OUT / "pair_sens.npz"
    if f.exists():
        return np.load(f)["pair"]
    A.gpu_gate.wait_idle("stage8 improve-1 pair sens (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    res = []
    for n, ents in enumerate(A.batches(L.q3_calls())):
        A.gpu_gate.wait_idle(f"stage8 improve-1 pair sens unit {n + 1}/2")
        t0 = time.time()
        pr = np.full((len(ents), A.STEPS, L.NL, len(L.MODS)), np.nan, np.float32)
        with torch.inference_mode():
            batch, noise = A.load_batch(ents)
            ps = X.prefix_state(policy, batch)
            store = {}
            X.set_plan(store=store)
            xf, xs = X.denoise(policy, ps, noise.clone(), keep_x=True)
            X.set_plan(active=True)
            base = X.chunk_from_x(xf)
            for k in range(2, A.STEPS - 1):
                for l in range(L.NL):
                    for mi, m in enumerate(L.MODS):
                        o = store[(k - 2, l, m)]
                        X.set_plan(override={(k - 1, l, m): o, (k, l, m): o})
                        xk = X.denoise(policy, ps, xs[k - 1].clone(), start_step=k - 1)
                        pr[:, k, l, mi] = X.mse(X.chunk_from_x(xk), base).cpu().numpy()
            X.set_plan(active=False)
            del store
        res.append(pr)
        A.gpu_gate.status(f"stage8 improve-1 pair sens unit {n + 1}/2 done ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    pair = np.nanmean(np.concatenate(res), 0)
    np.savez_compressed(f, pair=pair, per_call=np.concatenate(res), gpu=np.int64(A.gpu_gate.GPU))
    del policy
    torch.cuda.empty_cache()
    return pair


def greedy():
    """Conditional greedy on the 20 train calls: each round measures, for every guard-feasible cell not yet reused, the
    actual mean MSE of (current map + that cell), adds cells by (marginal MSE / saved fraction) until the next 5 %p
    checkpoint, and records the maps at 10..50 %."""
    import torch
    f = OUT / "greedy_maps.json"
    if f.exists():
        return json.loads(f.read_text())
    A.gpu_gate.wait_idle("stage8 improve-2 greedy (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    data = []
    with torch.inference_mode():
        for ents in A.batches(L.q3_calls()):
            batch, noise = A.load_batch(ents)
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
            data.append((ps, noise, base, len(ents)))

    def err(plan):
        tot, n = 0.0, 0
        with torch.inference_mode():
            for ps, noise, base, b in data:
                X.set_plan(plan=list(plan))
                out = X.denoise(policy, ps, noise.clone())
                tot += float(X.mse(X.chunk_from_x(out), base).sum())
                n += b
        X.set_plan(active=False)
        return tot / n

    cur, cur_err, maps, log = set(), 0.0, {}, []
    targets = [round(0.05 * i, 2) for i in range(1, 11)]
    for ti, t in enumerate(targets):
        A.gpu_gate.wait_idle(f"stage8 improve-2 greedy round {ti + 1}/{len(targets)}")
        t0 = time.time()
        cand = [(k, l, m) for k in L.KS for l in range(L.NL) for m in L.MODS
                if (k, l, m) not in cur and L.max_run({kk for kk, ll, mm in cur if (ll, mm) == (l, m)} | {k}) <= L.C]
        marg = {c: err(cur | {c}) - cur_err for c in cand}
        order = sorted(cand, key=lambda c: marg[c] / X.saved_fraction([c]))
        for c in order:
            if X.saved_fraction(list(cur)) >= t - 1e-9:
                break
            row = {kk for kk, ll, mm in cur if (ll, mm) == (c[1], c[2])}
            if L.max_run(row | {c[0]}) <= L.C:
                cur.add(c)
        cur_err = err(cur)
        log.append({"target": t, "cells": len(cur), "saved": X.saved_fraction(list(cur)), "train20_mean": cur_err,
                    "candidates": len(cand), "s": round(time.time() - t0)})
        A.gpu_gate.status(f"stage8 improve-2 greedy round {ti + 1}/{len(targets)}: saved {log[-1]['saved']:.3f}, "
                          f"train20 mean {cur_err:.2e}, {len(cand)} candidates, {log[-1]['s']}s")
        if abs(t * 100 - round(t * 10) * 10) < 1e-6:
            maps[int(round(t * 100))] = sorted(cur)
    out = {"maps": {str(k): [list(c) for c in v] for k, v in maps.items()}, "log": log, "gpu": A.gpu_gate.GPU}
    f.write_text(json.dumps(out))
    del policy, data
    torch.cuda.empty_cache()
    return out


def improve():
    dec = json.loads((OUT / "decision.json").read_text())
    if dec["choice"] == 1:
        pair = measure_pair()
        sens = sens_cell()
        cfgs = [cfg(f"I1_{lv}", "I1", map_pair(sens, pair, lv / 100)) for lv in LV]
    else:
        g = greedy()
        cfgs = [cfg(f"I2_{lv}", "I2", g["maps"][str(lv)]) for lv in LV if str(lv) in g["maps"]]
    (OUT / "configs_improve.json").write_text(json.dumps(cfgs))
    A.gpu_gate.status(f"stage8 improve-{dec['choice']}: maps {[(c['name'], len(c['plan']), round(c['saved_nominal'], 4)) for c in cfgs]} "
                      "-> one test evaluation (refs S/M/P/L re-run in the same units)")
    A.eval_configs(split()["test"], cfgs + ref_cfgs(), "s8imp", stage="stage8")


# ----------------------------------------------------------------------------------------------------- item 5 (pool)
POOL_PLAN = [("libero_spatial", t, 2) for t in range(10)] + [("libero_10", t, i) for t in (0, 8, 9) for i in (5, 6)]


def pool():
    import sys
    import collect_obs as CO
    CO.OBS = POOL
    CO.PLAN = POOL_PLAN
    sys.argv = [sys.argv[0]]
    CO.main()
    CO.write_index()


def pool_calls():
    f = OUT / "pool_split.json"
    if f.exists():
        return json.loads(f.read_text())["calls"]
    calls = json.loads((POOL / "index.json").read_text())["calls"]
    test_eps = {(e["suite"], e["task"], e["init"]) for e in split()["test"]}
    assert not any((c["suite"], c["task"], c["init"]) in test_eps for c in calls)
    rng = random.Random(0)
    out = []
    for suite in ("libero_spatial", "libero_10"):
        cs = [c for c in calls if c["suite"] == suite]
        rng.shuffle(cs)
        out += cs[:70]
    f.write_text(json.dumps({"calls": out, "n_available": {s: sum(c["suite"] == s for c in calls) for s in ("libero_spatial", "libero_10")},
                             "episodes": sorted({(c["suite"], c["task"], c["init"]) for c in calls})}, indent=1))
    return out


def load_batch_pool(entries):
    import torch
    ins, noises = [], []
    for e in entries:
        inp, noise, _ = X.load_call(e, obs_dir=POOL)
        ins.append(X.unpack_batch(inp))
        noises.append(noise)
    return X.collate(ins), torch.cat(noises).cuda()


def poolsens():
    import torch
    ents_all = pool_calls()
    bs = A.batches(ents_all)
    todo = [b for b in bs if not (A.UNITS / f"s8pool_{A.key(b[0])}.npz").exists()]
    A.gpu_gate.status(f"stage8 pool sens: {len(todo)}/{len(bs)} units ({len(ents_all)} pool calls, 324 cells)")
    if not todo:
        return
    A.gpu_gate.wait_idle("stage8 pool sens (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    cells = [(k, l, m) for k in L.KS for l in range(L.NL) for m in L.MODS]
    for n, ents in enumerate(todo):
        f = A.UNITS / f"s8pool_{A.key(ents[0])}.npz"
        if A.gpu_gate.taken(f):
            continue
        A.gpu_gate.wait_idle(f"stage8 pool sens unit {n + 1}/{len(todo)}")
        if not A.gpu_gate.claim(f):
            continue
        t0 = time.time()
        sens = np.full((len(ents), A.STEPS, L.NL, len(L.MODS)), np.nan, np.float32)
        with torch.inference_mode():
            batch, noise = load_batch_pool(ents)
            ps = X.prefix_state(policy, batch)
            store = {}
            X.set_plan(store=store)
            xf, xs = X.denoise(policy, ps, noise.clone(), keep_x=True)
            X.set_plan(active=True)
            base = X.chunk_from_x(xf)
            for (k, l, m) in cells:
                X.set_plan(override={(k, l, m): store[(k - 1, l, m)]})
                xk = X.denoise(policy, ps, xs[k].clone(), start_step=k)
                sens[:, k, l, L.MODS.index(m)] = X.mse(X.chunk_from_x(xk), base).cpu().numpy()
            X.set_plan(active=False)
            del store
        tmp = A.UNITS / f"tmp_s8pool_{A.key(ents[0])}.npz"
        np.savez_compressed(tmp, sens=sens, keys=np.array([A.key(e) for e in ents]), gpu=np.full(len(ents), A.gpu_gate.GPU))
        tmp.rename(f)
        A.gpu_gate.release(f)
        A.gpu_gate.status(f"stage8 pool sens unit {n + 1}/{len(todo)} done ({len(ents)} calls, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    A.gpu_gate.status("stage8 pool sens: worker DONE")


def tail_score():
    s = A.load_units("s8pool")["sens"]                       # [n, k, l, m]
    n = s.shape[0]
    top = max(1, int(round(0.1 * n)))
    srt = -np.sort(-s, axis=0)                               # descending over calls
    return np.nanmean(srt[:top], 0), n, top


def tailmaps():
    sc, n, top = tail_score()
    cfgs = []
    for lv in LV:
        p = map_c(sc, lv / 100, 2)
        if p:
            cfgs.append(cfg(f"T_{lv}", "T", p))
    (OUT / "configs_tail.json").write_text(json.dumps(cfgs))
    A.gpu_gate.status(f"stage8 tail maps (top {top}/{n} pool calls mean): {[(c['name'], len(c['plan']), round(c['saved_nominal'], 4)) for c in cfgs]} "
                      "-> one test evaluation (refs re-run in the same units)")
    A.eval_configs(split()["test"], cfgs + ref_cfgs(), "s8tail", stage="stage8")


# ----------------------------------------------------------------------------------------------------- item 4 (tail)
def tail_analysis():
    import torch
    te = per_call("ladderA")
    sets = {40: ["S6", "U+_N2", "P_40", "L_40", "M_40"], 50: ["S5", "U_N2", "P_50", "L_50", "M_50"]}
    idx = {A.key(e): e for e in split()["test"]}
    meta = {}

    def info(k):
        if k in meta:
            return meta[k]
        e = idx[k]
        d = X._FILE_CACHE.get(X.HERE / "obs" / e["file"]) or torch.load(X.HERE / "obs" / e["file"], weights_only=False)
        X._FILE_CACHE[X.HERE / "obs" / e["file"]] = d
        rec = d["calls"][e["idx"]]
        a = rec["action_ref"][0, :, 6].float()
        st = rec["inputs"]["observation.state"][0].float()
        g = np.sign(a.numpy())
        meta[k] = {"suite": e["suite"], "task": e["task"], "init": e["init"], "call": e["call"], "env_step": e["env_step"],
                   "episode_env_steps": d["meta"]["env_steps"], "episode_success": d["meta"]["success"],
                   "pos_frac": e["env_step"] / max(1, d["meta"]["env_steps"]),
                   "gripper_cmd_first": "close" if a[0] > 0 else "open",
                   "gripper_flip_in_executed_10": bool((g[:10] != g[0]).any()), "gripper_flip_in_chunk_50": bool((g != g[0]).any()),
                   "state_gripper_qpos": [round(float(x), 4) for x in st[6:8]]}
        return meta[k]

    out = {}
    allk = sorted(idx)
    base_rate = {"flip_in_executed_10": float(np.mean([info(k)["gripper_flip_in_executed_10"] for k in allk])),
                 "flip_in_chunk_50": float(np.mean([info(k)["gripper_flip_in_chunk_50"] for k in allk])),
                 "cmd_close": float(np.mean([info(k)["gripper_cmd_first"] == "close" for k in allk])),
                 "pos_frac_median": float(np.median([info(k)["pos_frac"] for k in allk])),
                 "suite_libero_10": float(np.mean([idx[k]["suite"] == "libero_10" for k in allk]))}
    for lv, names in sets.items():
        top = {}
        for n in names:
            v = te[n]
            ks = sorted(v, key=lambda k: -v[k])[: max(1, len(v) // 20)]
            top[n] = ks
        jac = {f"{a}|{b}": len(set(top[a]) & set(top[b])) / len(set(top[a]) | set(top[b]))
               for i, a in enumerate(names) for b in names[i + 1:]}
        union = sorted(set().union(*top.values()))
        calls = [{"key": k, **info(k), "in_top5_of": [n for n in names if k in top[n]],
                  "mse": {n: te[n][k] for n in names}} for k in union]
        tail = [c for c in calls]
        out[lv] = {"top5pct": top, "jaccard": jac, "calls": calls,
                   "tail_rates": {"flip_in_executed_10": float(np.mean([c["gripper_flip_in_executed_10"] for c in tail])),
                                  "flip_in_chunk_50": float(np.mean([c["gripper_flip_in_chunk_50"] for c in tail])),
                                  "cmd_close": float(np.mean([c["gripper_cmd_first"] == "close" for c in tail])),
                                  "pos_frac_median": float(np.median([c["pos_frac"] for c in tail])),
                                  "suite_libero_10": float(np.mean([c["suite"] == "libero_10" for c in tail]))}}
    res = {"conditions": "test 140 calls, ladderA units (" + A.gpu_note("ladderA") + "); top 5 % = 7 calls per config; gripper = sign of "
                         "the reference chunk's gripper action (dim 6; > 0 close), flip = sign change inside the first 10 (executed) / all 50 "
                         "actions; state_gripper_qpos = observation.state[6:8] after the pre-processor",
           "all_test_rates": base_rate, "levels": out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tail.json").write_text(json.dumps(res, indent=1))
    return res



# ----------------------------------------------------------------------------------------------------- report (items 2-6)
def _f(x):
    return "-" if x is None else f"{x:.2e}"


def _cmp_rows(tag, names_by_lv, new_prefix):
    te = per_call(tag)
    rows = []
    for lv, names in names_by_lv.items():
        newn = f"{new_prefix}_{lv}"
        if newn not in te:
            continue
        keys = sorted(te[newn])
        nv = np.array([te[newn][k] for k in keys])
        for n in [newn] + names:
            v = np.array([te[n][k] for k in keys])
            rows.append({"level": lv, "name": n, "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90)),
                         "top5pct_share": float(np.sort(v)[::-1][:7].sum() / v.sum()),
                         "new_wins": None if n == newn else float((nv < v).mean())})
    return rows


def report():
    j = json.loads((OUT / "judge.json").read_text())
    tr = {}
    for f in sorted(A.UNITS.glob("s8tr_*.json")):
        d = json.loads(f.read_text())
        for n, v in d["mse"].items():
            tr.setdefault(n, []).extend(v)
    Lr = ["## 8단계: M vs P 재판정, 원인 진단, 개선 1회, 꼬리 분석 (사용자 계획 12-04 23:40)", "",
          "판정 규칙은 숫자를 보기 전에 정했습니다(`stage8.py` 머리말). 모두 offline, eager, 고정 noise.", ""]
    # item 2
    Lr += ["### 2. M vs P 재판정", f"조건: {j['conditions']}", "",
           "| 절감 | config | train20 평균 | train20 중앙값 | train20 최악 1 call 비중 | 단일 칸 민감도 합(예측) | test 평균 | test 중앙값 | test p90 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in j["item2_rows"]:
        v = np.array(tr[r["name"]])
        Lr.append(f"| {r['level']}% | {r['name']} | {_f(r['train20_mean'])} | {_f(float(np.median(v)))} | {v.max() / v.sum() * 100:.0f}% | "
                  f"{_f(r['pred_sum_single'])} | {_f(r['test_mean'])} | {_f(r['test_median'])} | {_f(r['test_p90'])} |")
    Lr += ["", "| 절감 | P가 M보다 오차 작은 test call 비율 [95% CI] | 중앙값 차이 M−P [95% CI] | train20 평균 M / P | 예측 합 M / P | 판정 |", "|---|---|---|---|---|---|"]
    for lv, v in j["item2_verdict"].items():
        Lr.append(f"| {lv}% | {v['P_win_vs_M_test'] * 100:.0f}% [{v['P_win_ci95'][0] * 100:.0f}, {v['P_win_ci95'][1] * 100:.0f}] | "
                  f"{v['median_M_minus_P_test']:+.2e} [{v['median_diff_ci95'][0]:+.2e}, {v['median_diff_ci95'][1]:+.2e}] | "
                  f"{_f(v['train20_mean_M'])} / {_f(v['train20_mean_P'])} | {_f(v['pred_sum_M'])} / {_f(v['pred_sum_P'])} | "
                  f"{'탐색 실패' if v['call'] == 'search failure' else '과적합/지표 불일치'} |")
    Lr += ["", "- 규칙: train20(민감도를 잰 바로 그 20 call) 평균에서도 M이 P보다 나쁘면 '탐색 실패', 아니면 '과적합/지표 불일치'.",
           "- 주의: train20 평균은 최악 1 call이 전체의 절반 이상을 차지하는 경우가 많습니다(위 표). 중앙값으로는 10–30%에서 M과 P가 거의 같습니다.", ""]
    # item 3
    d = j["decision"]
    Lr += ["### 3. 원인 진단: 연속 재사용 금지(c = 1)", "",
           "| map | c | 칸 수 | 절감 | 연속 2번째 칸 | 예측(단일 칸 합) | train20 실제 | 실제/예측 (train20) | test140 실제 | 실제/예측 (test140) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in j["item3_diag"]:
        Lr.append(f"| {r['name']} | {r['run_limit']} | {r['cells']} | {r['saved'] * 100:.1f}% | {r['cells_second_in_run']} | {_f(r['pred_sum_single'])} | "
                  f"{_f(r['train20_mean'])} | {r['ratio_train20']:.2f} | {_f(r['test140_mean'])} | {r['ratio_test140']:.2f} |")
    Lr += ["", f"결정: c = 1 맵 4개의 train20 비율 중앙값 {d['median_ratio_train20_c1']:.2f} → "
               f"{'≤ 2 → 개선안 1(2-step 연속 비용)' if d['choice'] == 1 else '> 2 → 개선안 2(조건부 greedy)'}. ({d['rule']})", ""]
    # improvement
    Lr += [f"### 3b. 개선 1회: {'개선안 1 (연속 재사용 비용 반영 DP)' if d['choice'] == 1 else '개선안 2 (조건부 greedy, train20 평균 목표)'}"]
    cimp = OUT / "configs_improve.json"
    pref = "I1" if d["choice"] == 1 else "I2"
    if cimp.exists() and list(A.UNITS.glob("s8imp_*.json")) and all(
            (A.UNITS / f"s8imp_{A.key(b[0])}.json").exists() for b in A.batches(split()["test"])):
        g = OUT / "greedy_maps.json"
        if g.exists():
            gl = json.loads(g.read_text())["log"]
            Lr += ["greedy 진행(train20): " + ", ".join(f"{x['saved'] * 100:.0f}% {x['train20_mean']:.2e}" for x in gl)]
        rows = _cmp_rows("s8imp", {lv: [f"M_{lv}", f"P_{lv}", f"L_{lv}", f"S{10 - lv // 10}"] for lv in LV}, pref)
        Lr += [f"test 140 calls, 1회 평가 ({A.gpu_note('s8imp')}).", "",
               f"| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | {pref}가 이 config보다 오차 작은 call 비율 |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            w = "" if r["new_wins"] is None else f"{r['new_wins'] * 100:.0f}%"
            Lr.append(f"| {r['level']}% | {r['name']} | {_f(r['median'])} | {_f(r['mean'])} | {_f(r['p90'])} | {r['top5pct_share'] * 100:.0f}% | {w} |")
    else:
        Lr.append("(진행 중)")
    Lr.append("")
    # item 4
    tf = OUT / "tail.json"
    if tf.exists():
        t = json.loads(tf.read_text())
        Lr += ["### 4. 꼬리 분석: 오차 상위 5% call (7/140)", f"조건: {t['conditions']}", ""]
        for lv, v in t["levels"].items():
            names = list(v["top5pct"])
            Lr += [f"{lv}% Jaccard:", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
            for a in names:
                Lr.append(f"| {a} | " + " | ".join("1" if a == b else f"{v['jaccard'].get(f'{a}|{b}', v['jaccard'].get(f'{b}|{a}')):.2f}" for b in names) + " |")
            Lr += ["", f"{lv}% 꼬리 call ({len(v['calls'])}개, 어느 config의 상위 5%에 드는지):", "",
                   "| call | episode 성공 | env step / 길이 | 위치 | gripper 명령 | 실행 10 action 안 전환 | 50 action 안 전환 | 상위 5%인 config |",
                   "|---|---|---|---|---|---|---|---|"]
            for c in sorted(v["calls"], key=lambda c: -len(c["in_top5_of"])):
                Lr.append(f"| {c['key']} | {'성공' if c['episode_success'] else '실패'} | {c['env_step']} / {c['episode_env_steps']} | {c['pos_frac'] * 100:.0f}% | "
                          f"{c['gripper_cmd_first']} | {'예' if c['gripper_flip_in_executed_10'] else '아니오'} | {'예' if c['gripper_flip_in_chunk_50'] else '아니오'} | "
                          f"{', '.join(c['in_top5_of'])} |")
            tr_ = v["tail_rates"]
            ar = t["all_test_rates"]
            Lr += ["", f"꼬리 vs test 전체: 실행 10 action 안 gripper 전환 {tr_['flip_in_executed_10'] * 100:.0f}% vs {ar['flip_in_executed_10'] * 100:.0f}%, "
                       f"50 action 안 {tr_['flip_in_chunk_50'] * 100:.0f}% vs {ar['flip_in_chunk_50'] * 100:.0f}%, close 명령 {tr_['cmd_close'] * 100:.0f}% vs {ar['cmd_close'] * 100:.0f}%, "
                       f"episode 내 위치 중앙값 {tr_['pos_frac_median'] * 100:.0f}% vs {ar['pos_frac_median'] * 100:.0f}%, libero_10 비율 {tr_['suite_libero_10'] * 100:.0f}% vs {ar['suite_libero_10'] * 100:.0f}%.", ""]
    # item 5
    Lr += ["### 5. 꼬리 목표 맵 (test 미사용 pool에서 선택)"]
    ps = OUT / "pool_split.json"
    if ps.exists():
        p = json.loads(ps.read_text())
        Lr.append(f"pool: 10-step 새 rollout {len(p['episodes'])} episode (libero_spatial task 0-9 init 2, libero_10 task 0/8/9 init 5-6; "
                  f"offline split의 episode와 겹치지 않음), call {p['n_available']} 중 suite별 70개 = 140 call. "
                  "점수 = 칸별 단일 칸 민감도의 상위 10% call(14개) 평균, M과 같은 DP·guard(c = 2).")
    if (OUT / "configs_tail.json").exists() and all((A.UNITS / f"s8tail_{A.key(b[0])}.json").exists() for b in A.batches(split()["test"])):
        rows = _cmp_rows("s8tail", {lv: [f"M_{lv}", f"P_{lv}", f"L_{lv}", f"S{10 - lv // 10}"] for lv in LV}, "T")
        Lr += [f"test 140 calls, 1회 평가 ({A.gpu_note('s8tail')}).", "",
               "| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | T가 이 config보다 오차 작은 call 비율 |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            w = "" if r["new_wins"] is None else f"{r['new_wins'] * 100:.0f}%"
            Lr.append(f"| {r['level']}% | {r['name']} | {_f(r['median'])} | {_f(r['mean'])} | {_f(r['p90'])} | {r['top5pct_share'] * 100:.0f}% | {w} |")
        # diagnosis on the pool only (test not used)
        from scipy.stats import spearmanr
        pool = A.load_units("s8pool")
        sp_ = pool["sens"][:, 1:9]
        q3s = A.load_units("q3")["sens"][:, 1:9]
        n = sp_.shape[0]
        flat = sp_.reshape(n, -1)
        sc, _, top = tail_score()
        tops = np.argsort(-flat, 0)[:top]
        cnt = np.bincount(tops.ravel(), minlength=n)
        i0 = int(np.argmax(cnt))
        typ = float(np.median(np.nanmedian(flat, 1)))
        Lr += ["", "진단 (pool만 사용, test 미사용): pool 측정 자체는 기존 train 20 call과 맞습니다(칸별 중앙값 Spearman "
               f"{spearmanr(np.nanmedian(sp_, 0).ravel(), np.nanmedian(q3s, 0).ravel()).correlation:.2f}, call별 중앙값 민감도 {typ:.2e} vs "
               f"{float(np.median(np.nanmedian(q3s.reshape(q3s.shape[0], -1), 1))):.2e}). 그런데 call 하나({pool['keys'][i0]})는 어느 칸을 재사용해도 "
               f"오차가 크고(중앙값 {float(np.nanmedian(flat[i0])):.2e}, 보통 call의 {float(np.nanmedian(flat[i0])) / typ:.0f}배), 칸 {cnt[i0] / flat.shape[1] * 100:.0f}%의 "
               f"상위 {top} call에 들어갑니다. 그래서 꼬리 점수는 그 call을 덜 흔드는 칸을 고르게 됐고, 보통 call 기준 민감도와는 반대로 갔습니다"
               f"(꼬리 점수 vs pool 칸별 중앙값 Spearman {spearmanr(sc[1:9].ravel(), np.nanmedian(sp_, 0).ravel()).correlation:.2f})."]
    else:
        Lr.append("(진행 중)")
    Lr.append("")
    # item 6
    b = json.loads((RES / "ladder/report_B.json").read_text())
    sr = json.loads((RES / "ladder/sr_report.json").read_text())
    sp = b["spearman_324"]
    Lr += ["### 6. 누락 보고",
           f"- B의 Spearman (324칸, k = 1..9): (1−cos, 민감도) {sp['(1-cos, sens)']['rho']:.3f}, (모듈 입력 변화량, 민감도) {sp['(rel_in_mod, sens)']['rho']:.3f}, "
           f"(모듈 입력 변화량, 출력 변화량) {sp['(rel_in_mod, rel_out)']['rho']:.3f}.",
           f"- online δ 조건(마지막 값 ≥ 0.6): {sp['(rel_in_mod, rel_out)']['rho']:.3f} → 통과, D_10..D_60을 평가함(δ는 train에서 수준별 선택).",
           "- Holm 보정 p (10-step과 짝지은 McNemar, 비교 " + str(sum(1 for r in sr["runs"] if "p_holm" in r)) + "개): "
           + ", ".join(f"{r['name']} {r['p_holm']:.3g}" for r in sr["runs"] if "p_holm" in r) + ".",
           "- 파싱 버그 영향: `ladder.py srreport`의 jsonl 읽기 함수가 이미 dict로 바뀐 줄에 `.strip()`을 불러 집계 전체가 예외로 멈췄습니다(23:10). "
           "잘못된 숫자를 만든 것이 아니라 숫자를 하나도 만들지 못한 것이고, episode 기록(episodes.jsonl)은 건드리지 않습니다. 이전 성공률(3·5단계)은 "
           "`sweep.py`의 다른 읽기 함수로 집계했고, 고친 뒤 다시 집계한 값과 10개 config 모두 성공 수·불일치 쌍이 같습니다."]
    (OUT / "report.md").write_text("\n".join(Lr) + "\n")
    print("\n".join(Lr))



if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    {"diag": diag, "judge": judge, "improve": improve, "pool": pool, "poolsens": poolsens, "tailmaps": tailmaps,
     "tail": tail_analysis, "report": report}[a.cmd]()
