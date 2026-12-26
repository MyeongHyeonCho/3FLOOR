"""Stage 9, revised plan (user, 2026-12-05 ~17:20; replaces the first stage-9 plan; last improvement round, frozen for the
presentation whatever the result) + GPU policy change (user, 12-05 ~17:25). The greedy itself is `stage9.py greedy`
(unchanged algorithm, resumed from its per-round state); this file holds everything added by the revised plan.

    python stage9b.py gpucheck       # GPU: A. incremental outputs of 3 cells on the greedy snapshot (pool 40), per GPU
    python stage9b.py worker         # GPU: GPU0 -> check first (B-1 / B-2), then the job queue; GPU1 -> job queue
    python stage9b.py i2table        # CPU: item 3 table from existing files (+ the GPU re-run once it exists)
    python stage9b.py bumaps         # CPU: item 2 maps for n = 3, 5, 9 (no GPU)
    python stage9b.py report         # CPU: results/stage9/report.md (SUMMARY.md "9단계")

Rules fixed before the numbers they govern were seen:
  GPU  both GPUs pass the same gate: util <= 10 % (excluding this process) and free memory incl. this process >= 10 GB
       (the plan said 16 GB; the user asked to relax it - the largest job here, the greedy, holds ~10.5 GB). Otherwise
       wait and re-check every 5 min. No GPU0 memory-only gate, no GPU0 hand-over of the greedy.
  A    snapshot = greedy map at the restart + 3 feasible cells (first at k = 2, 5, 8). Incremental outputs (chunks) on the
       40 pool calls on GPU1 and GPU0. Bit-equal -> B-1 (split each round's candidates over both GPUs), else B-2: greedy
       on GPU1 only, GPU0 takes the independent jobs below. One job runs on one GPU and every test evaluation re-runs
       its references in the same units; tables carry the GPU.
  1    per level, G / MD40 / MD / M / P / L / S (+ M-BU): (a) pool-40 median, mean; (b) test median, mean, p90;
       (c) win rate vs P and median difference vs P, paired bootstrap 95 % CI (10000 resamples, seed 0).
       Verdict for G on point medians: test median < P's -> "합산 예측이 원인"; else pool-40 median < P's -> "과적합";
       else "탐색 범위 문제". Rows whose test mean or p90 exceeds 2 x M's (same evaluation) are flagged.
  2    M-BU: l(layer, module) = median over the 140 pool calls x steps 1-8 of the single-cell sensitivity; U_n = the n
       highest. Map = M's DP (Q3 score / MAC, c = 2) with the Bubbling-Union repair inside the lambda bisection: at
       step k, if the MLP of some layer l' is computed, every U_n cell with layer < l' is computed too; lambda is
       bisected so the repaired map still saves >= the target. With U empty it reproduces M (checked).
       n in {3, 5, 9} chosen on pool-40 real runs only: smallest geometric mean over 10-50 % of
       median(M-BU_n) / median(M) (tie -> smaller n). One test evaluation of that n (tag s9bu, MD/M/P/L/S re-run in
       the same units). actual / predicted on pool 40 = mean MSE / sum over the plan of the pool-40 mean single-cell
       sensitivity, for M and every M-BU_n.
  3    I2 (stage-8 conditional greedy): logged train-20 mean vs a re-run of the I2 maps on the same 20 calls (tag s9i2tr,
       with M/P/L/S), and the stage-8 test evaluation (s8imp).
  4    calls = union of the top 5 % (7 / 140) test calls of every config in s9med, s9bu, s9grd, plus pool call
       libero_10_t8_i5_c29. 10-step no-reuse outputs with noise seeds 0-4; v = median of the 10 pairwise MSEs.
       r = error / v for every (evaluation, config) in which the call is in the top 5 % (c29: every M/P/L/MD config at
       10-50 % and S, on its stored noise). "multimodal" if 0.1 <= median r <= 10. Appendix only: test median / mean
       without the multimodal calls; the main metrics stay as they are.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

import analyze as A
import ladder as L
import stage8 as S8
import stage9 as S9
import x2core as X

RES = S9.RES
OUT = S9.OUT
LV = S9.LV
G = A.gpu_gate
SNAP = OUT / "gpucheck_snapshot.json"
JOBS = ["buselect", "butest", "i2train", "seeds", "seeds_final"]
PRE = {"butest": ["buselect"], "seeds_final": ["seeds", "butest", "@s9grd"]}
SEEDS = 5
C29 = "libero_10_t8_i5_c29"


def _wjson(f, obj):
    S9._wjson(f, obj)


def _q4():
    return {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}


def greedy_done():
    return S9.STATE.exists() and json.loads(S9.STATE.read_text())["done"]


def _isdone(j):
    return S9._done("s9grd") if j == "@s9grd" else (OUT / f"job_{j}.done").exists()


def all_jobs_done():
    return all(_isdone(j) for j in JOBS)


def _gate(tag):
    """GPU gate that gives up (False) once every job is done (another GPU finished them)."""
    waited = False
    while True:
        if all_jobs_done():
            return False
        ok, st = G.is_idle()
        if ok:
            if waited:
                G.status(f"{tag}: GPU{G.GPU} idle -> start")
            return True
        if not waited:
            others = ", ".join(f"{p['user']}:{p['mem_mb']}MB" for p in st["other_procs"]) or "none"
            G.status(f"{tag}: WAIT - GPU{G.GPU} not idle (util {st['util_excl_self']}% excl. self, free {st['free_incl_self_mb']} MB; "
                     f"{others}); re-check every {G.RECHECK_S // 60} min (no further WAIT lines)")
        waited = True
        time.sleep(G.RECHECK_S)


def _policy():
    X.set_determinism()
    policy, *_ = X.build_policy()
    return policy


def _empty():
    import torch
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------- A. GPU check
def snapshot():
    if SNAP.exists():
        return json.loads(SNAP.read_text())
    st = json.loads(S9.STATE.read_text())
    cur = {tuple(c) for c in st["cur"]}
    cf = S9.feasible(cur)
    cands = [next(c for c in cf if c[0] == k) for k in (2, 5, 8)]
    snap = {"round": len(st["log"]), "cur": [list(c) for c in sorted(cur)], "cands": [list(c) for c in cands]}
    _wjson(SNAP, snap)
    return snap


def outputs(run, cur, cands):
    torch = run.torch
    base, cur_o, cand_o = [], [], [[] for _ in cands]
    with torch.inference_mode():
        for ps, noise, b in run.data:
            store = {}
            X.set_plan(plan=list(cur), store=store)
            xf, xs = X.denoise(run.policy, ps, noise.clone(), keep_x=True)
            base.append(b.cpu().numpy())
            cur_o.append(X.chunk_from_x(xf).cpu().numpy())
            for i, (k, l, m) in enumerate(cands):
                X.set_plan(plan=list(cur) + [(k, l, m)])
                X.CTX.cache = {(ll, mm): store[(k - 1, ll, mm)] for ll in range(L.NL) for mm in L.MODS}
                out = X.denoise(run.policy, ps, xs[k].clone(), start_step=k)
                cand_o[i].append(X.chunk_from_x(out).cpu().numpy())
            del store, xs
    X.set_plan(active=False)
    return np.concatenate(base), np.concatenate(cur_o), np.stack([np.concatenate(c) for c in cand_o])


def gpucheck():
    f = OUT / f"gpucheck_gpu{G.GPU}.npz"
    if not f.exists():
        snap = snapshot()
        G.wait_idle(f"stage9b GPU check GPU{G.GPU} (load)")
        policy = _policy()
        run = S9.Runner(policy, S9.greedy_calls())
        base, cur_o, cand_o = outputs(run, {tuple(c) for c in snap["cur"]}, [tuple(c) for c in snap["cands"]])
        tmp = OUT / f"tmp_gpucheck_gpu{G.GPU}.npz"
        np.savez_compressed(tmp, base=base, cur=cur_o, cand=cand_o, gpu=np.int64(G.GPU))
        tmp.rename(f)
        G.status(f"stage9b GPU check: GPU{G.GPU} outputs saved (snapshot round {snap['round']}, cells {snap['cands']})")
        del run, policy
        _empty()
    return compare()


def compare():
    f0, f1 = OUT / "gpucheck_gpu0.npz", OUT / "gpucheck_gpu1.npz"
    if not (f0.exists() and f1.exists()):
        return None
    a, b = np.load(f0), np.load(f1)
    out = {"snapshot": json.loads(SNAP.read_text())}
    for k in ("base", "cur", "cand"):
        out[f"{k}_bit_equal"] = bool(np.array_equal(a[k], b[k]))
        out[f"{k}_max_abs_diff"] = float(np.abs(a[k].astype(np.float64) - b[k]).max())
    # size of the GPU difference against the reuse error it would have to rank: per call MSE(GPU0, GPU1) / MSE(cand, base)
    d = ((a["cand"].astype(np.float64) - b["cand"]) ** 2).reshape(3, a["cand"].shape[1], -1).mean(-1)
    e = ((b["cand"].astype(np.float64) - b["base"][None]) ** 2).reshape(3, b["cand"].shape[1], -1).mean(-1)
    out["cand_gpu_diff_over_reuse_err_median"] = float(np.median(d / np.maximum(e, 1e-30)))
    out["bit_equal"] = all(out[f"{k}_bit_equal"] for k in ("base", "cur", "cand"))
    out["decision"] = "B-1" if out["bit_equal"] else "B-2"
    _wjson(OUT / "gpucheck.json", out)
    return out


# ----------------------------------------------------------------------------------------------------- 2. M-BU
def ell():
    s = A.load_units("s8pool")["sens"][:, 1:9]                       # [n, 8 steps, NL, 2]
    return np.nanmedian(s.reshape(-1, L.NL, len(L.MODS)), 0)          # [NL, 2]


def u_set(n):
    e = ell()
    order = sorted(((l, m) for l in range(L.NL) for m in L.MODS), key=lambda lm: -e[lm[0], L.MODS.index(lm[1])])
    return order[:n]


def bu_repair(plan, U):
    P = set(tuple(c) for c in plan)
    for k in L.KS:
        comp = [l for l in range(L.NL) if (k, l, "mlp") not in P]
        if not comp:
            continue
        lmax = max(comp)
        for lu, mu in U:
            if lu < lmax:
                P.discard((k, lu, mu))
    return sorted(P)


def map_bu(target, U):
    rows = L.rows_cell(S8.sens_cell())
    vals = [s for sc, _, _ in rows for s in sc.values() if np.isfinite(s)]
    scale = float(np.median(vals)) + 1e-30
    ref = L.MACM["mlp"]

    def mk(lam):
        plan = []
        for sc, mac, cells in rows:
            for k in A._dp_cell({k: sc[k] / scale - lam * mac / ref for k in L.KS}, L.C):
                plan += cells(k)
        return bu_repair(plan, U)

    return L._bisect(mk, target)


def bumaps():
    f = OUT / "bu_maps.json"
    if f.exists():
        return json.loads(f.read_text())
    q4 = _q4()
    check = {lv: sorted(map(tuple, map_bu(lv / 100, []))) == sorted(map(tuple, q4[f"M_{lv}"]["plan"])) for lv in LV}
    assert all(check.values()), f"M-BU with U empty does not reproduce M: {check}"
    e = ell()
    out = {"ell": e.tolist(), "check_U_empty_equals_M": check, "n": {}}
    for n in (3, 5, 9):
        U = u_set(n)
        cf = []
        for lv in LV:
            p = map_bu(lv / 100, U)
            M = {tuple(c) for c in q4[f"M_{lv}"]["plan"]}
            c = S8.cfg(f"MBU{n}_{lv}", "MBU", p, U=[list(u) for u in U], n=n)
            c["vs_M"] = {"only_MBU": len({tuple(x) for x in p} - M), "only_M": len(M - {tuple(x) for x in p})}
            cf.append(c)
        out["n"][str(n)] = {"U": [list(u) for u in U], "cfgs": cf}
    _wjson(f, out)
    for n, v in out["n"].items():
        print(n, v["U"], [(c["name"], len(c["plan"]), round(c["saved_nominal"], 4), c["vs_M"]) for c in v["cfgs"]])
    return out


def pool40_sens_mean():
    u = A.load_units("s8pool")
    keys = [A.key(e) for e in S9.greedy_calls()]
    idx = [list(u["keys"]).index(k) for k in keys]
    return np.nanmean(u["sens"][idx], 0)                               # [k, l, m]


def job_buselect():
    bm = bumaps()
    q4 = _q4()
    Ms = [S8.cfg(f"M_{lv}", "M", q4[f"M_{lv}"]["plan"]) for lv in LV]
    cfgs = Ms + [c for v in bm["n"].values() for c in v["cfgs"]]
    policy = _policy()
    run = S9.Runner(policy, S9.greedy_calls())
    res = {c["name"]: run.full(c).tolist() for c in cfgs}
    del run, policy
    _empty()
    score = {n: float(np.exp(np.mean([np.log(np.median(res[f"MBU{n}_{lv}"]) / np.median(res[f"M_{lv}"])) for lv in LV])))
             for n in (3, 5, 9)}
    chosen = min(score, key=lambda n: (score[n], n))
    sm = pool40_sens_mean()
    ratio = {c["name"]: float(np.mean(res[c["name"]]) / sum(sm[k, l, L.MODS.index(m)] for k, l, m in c["plan"])) for c in cfgs}
    _wjson(OUT / "bu_select.json", {"keys": [A.key(e) for e in S9.greedy_calls()], "mse": res, "score_geomean_median_ratio_vs_M": score,
                                    "chosen_n": chosen, "actual_over_pred_pool40": ratio, "gpu": G.GPU})
    sel = [dict(c, name=f"MBU_{c['name'].split('_')[1]}") for c in bm["n"][str(chosen)]["cfgs"]]
    _wjson(OUT / "configs_bu.json", sel)
    G.status(f"stage9b M-BU n selection (pool 40, GPU{G.GPU}): geomean median ratio vs M {({n: round(s, 3) for n, s in score.items()})} -> n = {chosen}")


def job_butest():
    cfgs = json.loads((OUT / "configs_bu.json").read_text()) + S9.md_cfgs() + S8.ref_cfgs()
    A.eval_configs(S8.split()["test"], cfgs, "s9bu", stage="stage9b")


# ----------------------------------------------------------------------------------------------------- 3. I2 post-hoc
def job_i2train():
    cfgs = json.loads((RES / "stage8/configs_improve.json").read_text()) + S8.ref_cfgs()
    A.eval_configs(L.q3_calls(), cfgs, "s9i2tr", stage="stage9b")


# ----------------------------------------------------------------------------------------------------- 4. extreme calls
def tail_entries():
    """{call key: [[tag, config, error], ...]} for every (evaluation, config) where the call is in the top 7 / 140."""
    calls = {}
    for tag in ("s9med", "s9bu", "s9grd"):
        if not S9._done(tag):
            continue
        for name, d in S8.per_call(tag).items():
            for k in sorted(d, key=lambda k: -d[k])[: max(1, len(d) // 20)]:
                calls.setdefault(k, []).append([tag, name, float(d[k])])
    return calls


def _seed_outputs(policy, ents, loader):
    import torch
    out = {}
    for b in A.batches(ents):
        with torch.inference_mode():
            batch, noise = loader(b)
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            outs = []
            for s in range(SEEDS):
                g = torch.Generator().manual_seed(s)
                nz = torch.randn(tuple(noise.shape), generator=g, dtype=noise.dtype).to(noise.device)
                outs.append(X.chunk_from_x(X.denoise(policy, ps, nz)))
            X.set_plan(active=False)
        for i, e in enumerate(b):
            pairs = [float(X.mse(outs[a][i:i + 1], outs[c][i:i + 1])) for a, c in itertools.combinations(range(SEEDS), 2)]
            out[A.key(e)] = {"v": float(np.median(pairs)), "pairs": pairs, "gpu": G.GPU}
    return out


def job_seeds():
    import torch
    f = OUT / "seedvar.json"
    sv = json.loads(f.read_text()) if f.exists() else {"calls": {}, "c29_err": None}
    test = {A.key(e): e for e in S8.split()["test"]}
    todo = [test[k] for k in tail_entries() if k not in sv["calls"]]
    need_c29 = C29 not in sv["calls"]
    if not todo and not need_c29:
        return
    policy = _policy()
    if todo:
        sv["calls"].update(_seed_outputs(policy, todo, A.load_batch))
    if need_c29:
        pe = next(e for e in json.loads((S8.POOL / "index.json").read_text())["calls"] if A.key(e) == C29)
        sv["calls"].update(_seed_outputs(policy, [pe], S8.load_batch_pool))
        q4 = _q4()
        la = {c["name"]: c for c in json.loads((RES / "ladder/configs_A.json").read_text())}
        md = {c["name"]: c for c in S9.md_cfgs()}
        cfgs = ([S8.cfg(f"M_{lv}", "M", q4[f"M_{lv}"]["plan"]) for lv in LV] + [S8.cfg(n, "P", la[n]["plan"]) for lv in LV for n in (f"P_{lv}",)]
                + [S8.cfg(n, "L", la[n]["plan"]) for lv in LV for n in (f"L_{lv}",)] + [md[f"MD_{lv}"] for lv in LV])
        err = {}
        with torch.inference_mode():
            batch, noise = S8.load_batch_pool([pe])
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
            for c in cfgs:
                X.set_plan(plan=[tuple(x) for x in c["plan"]])
                err[c["name"]] = float(X.mse(X.chunk_from_x(X.denoise(policy, ps, noise.clone())), base))
            for lv in LV:
                X.set_plan(active=True)
                err[f"S{10 - lv // 10}"] = float(X.mse(X.chunk_from_x(X.denoise(policy, ps, noise.clone(), num_steps=10 - lv // 10)), base))
            X.set_plan(active=False)
        sv["c29_err"] = {"err": err, "gpu": G.GPU}
    _wjson(f, sv)
    del policy
    _empty()
    G.status(f"stage9b seed variance: {len(todo)} test tail calls{' + ' + C29 if need_c29 else ''} (GPU{G.GPU}, {SEEDS} seeds)")


# ----------------------------------------------------------------------------------------------------- job queue
FN = {"buselect": job_buselect, "butest": job_butest, "i2train": job_i2train, "seeds": job_seeds, "seeds_final": job_seeds}


def jobs():
    while True:
        pending = [j for j in JOBS if not _isdone(j)]
        if not pending:
            G.status(f"stage9b GPU{G.GPU} worker: all jobs done")
            return
        progressed = False
        for j in pending:
            if not all(_isdone(p) for p in PRE.get(j, [])):
                continue
            f = OUT / f"job_{j}.done"
            if G.taken(f):
                continue
            if not _gate(f"stage9b job {j}"):
                return
            if not G.claim(f):
                continue
            t0 = time.time()
            G.status(f"stage9b job {j}: START (GPU{G.GPU})")
            FN[j]()
            f.write_text(json.dumps({"gpu": G.GPU, "s": round(time.time() - t0), "time": dt.datetime.now().isoformat(timespec="seconds")}))
            G.release(f)
            G.status(f"stage9b job {j}: DONE (GPU{G.GPU}, {time.time() - t0:.0f}s)")
            progressed = True
            break
        if not progressed:
            time.sleep(30)


def worker():
    if G.GPU == 0 and not greedy_done():
        chk = json.loads((OUT / "gpucheck.json").read_text()) if (OUT / "gpucheck.json").exists() else None
        if chk is None:
            if not _gate("stage9b GPU0 check"):
                return
            while not (OUT / "gpucheck_gpu1.npz").exists():
                if all_jobs_done() or greedy_done():
                    break
                time.sleep(30)
            if not (OUT / "gpucheck_gpu1.npz").exists():
                jobs()
                return
            chk = gpucheck()
            G.status(f"stage9b GPU check: {'bit-equal' if chk['bit_equal'] else 'NOT bit-equal'} "
                     f"(max abs diff cand {chk['cand_max_abs_diff']:.2e}, base {chk['base_max_abs_diff']:.2e}; "
                     f"median MSE(GPU0, GPU1) / reuse error {chk['cand_gpu_diff_over_reuse_err_median']:.2e}) -> {chk['decision']}")
        if chk["bit_equal"] and not greedy_done():
            G.status("stage9b: B-1 (bit-equal) - GPU0 worker stops here; the split greedy has to be enabled (Claude)")
            sys.exit(10)
    jobs()


# ----------------------------------------------------------------------------------------------------- 3. table (CPU)
def i2table():
    g = json.loads((RES / "stage8/greedy_maps.json").read_text())
    logged = {int(round(r["target"] * 100)): r["train20_mean"] for r in g["log"] if abs(r["target"] * 10 - round(r["target"] * 10)) < 1e-6}
    tr8 = S8.per_call("s8tr")                       # stage-8 diag: S/M/P/L on the 20 train calls (GPU0)
    re = S8.per_call("s9i2tr") if all((A.UNITS / f"s9i2tr_{A.key(b[0])}.json").exists() for b in A.batches(L.q3_calls())) else None
    te = S8.per_call("s8imp")
    rows = []
    for lv in LV:
        r = {"level": lv, "I2_logged_train20_mean": logged.get(lv), "gpu_logged": g["gpu"]}
        for n in (f"M_{lv}", f"P_{lv}", f"L_{lv}"):
            v = np.array(list(tr8[n].values()))
            r[f"{n[0]}_train20_mean_s8tr"], r[f"{n[0]}_train20_median_s8tr"] = float(v.mean()), float(np.median(v))
        if re is not None:
            for n in (f"I2_{lv}", f"M_{lv}", f"P_{lv}", f"L_{lv}"):
                v = np.array(list(re[n].values()))
                r[f"{n.split('_')[0]}_train20_mean_rerun"], r[f"{n.split('_')[0]}_train20_median_rerun"] = float(v.mean()), float(np.median(v))
        for n in (f"I2_{lv}", f"M_{lv}", f"P_{lv}", f"L_{lv}"):
            v = np.array(list(te[n].values()))
            r[f"{n.split('_')[0]}_test_median"], r[f"{n.split('_')[0]}_test_mean"] = float(np.median(v)), float(v.mean())
        r["I2_worse_than_P_and_L_on_train20_mean"] = bool(r["I2_logged_train20_mean"] > r["P_train20_mean_s8tr"] and r["I2_logged_train20_mean"] > r["L_train20_mean_s8tr"])
        rows.append(r)
    out = {"rows": rows, "start": "I2 started from the empty map (stage8.py greedy: cur = set()), not from P or L",
           "gpu_s8tr": sorted({json.loads(f.read_text()).get("gpu", 1) for f in A.UNITS.glob("s8tr_*.json")}),
           "gpu_s8imp": sorted({json.loads(f.read_text()).get("gpu", 1) for f in A.UNITS.glob("s8imp_*.json")}),
           "gpu_rerun": sorted({json.loads(f.read_text()).get("gpu", 1) for f in A.UNITS.glob("s9i2tr_*.json")}) if re is not None else None}
    _wjson(OUT / "i2table.json", out)
    return out


# ----------------------------------------------------------------------------------------------------- report
def _ev(tag):
    return S8.per_call(tag) if S9._done(tag) else None


def _row(te, name, lv, gpu, pool=None):
    keys = sorted(te[name])
    v = np.array([te[name][k] for k in keys])
    P = np.array([te[f"P_{lv}"][k] for k in keys])
    M = np.array([te[f"M_{lv}"][k] for k in keys])
    r = {"name": name, "gpu": gpu, "test_median": float(np.median(v)), "test_mean": float(v.mean()), "test_p90": float(np.percentile(v, 90))}
    if pool is not None and name in pool:
        r["pool40_median"], r["pool40_mean"] = float(np.median(pool[name])), float(np.mean(pool[name]))
    if not name.startswith("P_"):
        r["win_vs_P"] = float((v < P).mean())
        r["median_diff_vs_P"], r["median_diff_vs_P_ci"] = S9._ci_median_diff(v, P)
    r["tail_flag"] = bool(v.mean() > 2 * M.mean() or np.percentile(v, 90) > 2 * np.percentile(M, 90))
    r["mean_over_M"], r["p90_over_M"] = float(v.mean() / M.mean()), float(np.percentile(v, 90) / np.percentile(M, 90))
    return r


def _fmt_row(lv, r):
    f = S8._f
    w = "" if "win_vs_P" not in r else f"{r['win_vs_P'] * 100:.0f}%"
    ci = "" if "median_diff_vs_P" not in r else f"{r['median_diff_vs_P']:+.1e} [{r['median_diff_vs_P_ci'][0]:+.1e}, {r['median_diff_vs_P_ci'][1]:+.1e}]"
    fl = f"**꼬리 ↑** (평균 {r['mean_over_M']:.1f}×, p90 {r['p90_over_M']:.1f}× M)" if r["tail_flag"] else ""
    return (f"| {lv}% | {r['name']} | GPU{r['gpu']} | {f(r.get('pool40_median'))} | {f(r.get('pool40_mean'))} | {f(r['test_median'])} | "
            f"{f(r['test_mean'])} | {f(r['test_p90'])} | {w} | {ci} | {fl} |")


def _gpu_of(tag):
    return "+".join(str(g) for g in sorted({json.loads(f.read_text()).get("gpu", 1) for f in A.UNITS.glob(f"{tag}_*.json")}))


def report():
    rep = {}
    f = S8._f
    Lr = ["## 9단계 중앙값 목표 · 정확한 greedy · M-BU (사용자 계획 12-05, 수정본 17:20; 이 라운드 후 발표용으로 동결)", "",
          "선택에는 test 140 call을 쓰지 않았습니다(8단계 pool만 사용). 규칙은 `stage9.py`·`stage9b.py` 머리말에 해당 수치를 보기 전에 적어 두었습니다. "
          "GPU 정책(12-05 17:25): 두 GPU 모두 같은 유휴 판정(사용률 ≤ 10%, 여유 메모리 ≥ 10 GB, 자기 프로세스 포함; 계획의 16 GB를 사용자 요청으로 완화)을 통과할 때만 사용.", ""]
    # ---- 0. MD
    Lr += ["### 0. 중앙값 목표 맵 (MD) — 추가 실행 없음",
           "점수 = 8단계 pool 140 call(test와 episode가 겹치지 않음)에서 이미 잰 칸별 단일 칸 민감도의 **중앙값**. M과 같은 점수/MAC DP·guard. 새 선택 측정 없음.", ""]
    md = _ev("s9med")
    if md is not None:
        t, rows = S9._table("s9med", "MD", ["M_{lv}", "P_{lv}", "L_{lv}", "S{s}"])
        Lr += t
        rep["md"] = rows
        r40 = next(r for r in rows if r["level"] == 40 and r["name"] == "MD_40")
        m40 = next(r for r in rows if r["level"] == 40 and r["name"] == "M_40")
        Lr += ["", f"**꼬리 표시 (40%)**: MD_40은 중앙값이 M_40과 비슷하지만(CI가 0 포함) 평균 {r40['mean'] / m40['mean']:.2f}배, "
                   f"p90 {r40['p90'] / m40['p90']:.1f}배로 꼬리가 커졌습니다. 중앙값만 목표로 하면 꼬리를 보지 않는다는 점이 드러난 구간입니다."]
    # ---- A. GPU check
    Lr += ["", "### A. GPU 일치 확인"]
    if (OUT / "gpucheck.json").exists():
        c = json.loads((OUT / "gpucheck.json").read_text())
        Lr.append(f"greedy round {c['snapshot']['round']} 맵 + 칸 {c['snapshot']['cands']}의 증분 실행, pool 40 call: "
                  f"{'비트 동일' if c['bit_equal'] else '비트 단위로 다름'} (최대 절대 차: 기준 {c['base_max_abs_diff']:.1e}, 현재 맵 {c['cur_max_abs_diff']:.1e}, 후보 {c['cand_max_abs_diff']:.1e}; "
                  f"GPU 간 MSE / 재사용 오차 중앙값 {c['cand_gpu_diff_over_reuse_err_median']:.1e}) → {c['decision']}"
                  + (" (greedy는 GPU1에서만, GPU0은 독립 작업)." if c["decision"] == "B-2" else "."))
    elif (OUT / "gpucheck_gpu1.npz").exists():
        Lr.append("GPU1 출력 저장 완료. GPU0은 유휴 판정을 통과하지 못해(sbkim 작업) 아직 비교하지 못했습니다. 그동안 greedy는 GPU1에서만 진행합니다.")
    else:
        Lr.append("(대기 중)")
    # ---- 1. G table
    Lr += ["", "### 1. 정확한 greedy (G, 목표 = pool 40 call 오차 중앙값)"]
    if S9.STATE.exists():
        st = json.loads(S9.STATE.read_text())
        lg = st["log"]
        gp = sorted({r["gpu"] for r in lg})
        Lr.append(f"선택 call: pool 140 중 suite별 앞 20개 = 40 call. 매 round 가능한 칸 전부를 실제로 돌려(현재 맵 + 그 칸) 오차 중앙값 증가/절감이 가장 작은 칸 1개를 추가. "
                  f"round {len(lg)}회{' (완료)' if st['done'] else ' (진행 중)'}, 계산 시간 합 {sum(r['s'] for r in lg) / 3600:.1f} h (GPU{'+'.join(map(str, gp))}, eager). "
                  f"증분 실행 확인: {'전체 실행과 비트 동일' if st['check'] and st['check']['bit_equal'] else st['check']}.")
    grd = _ev("s9grd")
    bu = _ev("s9bu")
    pool = json.loads((OUT / "greedy_train40.json").read_text())["mse"] if (OUT / "greedy_train40.json").exists() else None
    bsel = json.loads((OUT / "bu_select.json").read_text()) if (OUT / "bu_select.json").exists() else None
    if grd is not None or bu is not None:
        Lr += ["", "(a) 선택 pool 40 call, (b) test 140 call(1회 평가), (c) P 대비. 같은 평가 안에서만 비교(G·MD40·MD·M·P·L·S는 s9grd, M-BU는 s9bu에서 각자 M/P를 다시 돌림). "
                   "평균이나 p90이 같은 평가의 M보다 2배 넘게 나쁜 행은 **꼬리 ↑**로 표시.", "",
               "| 절감 | config | GPU | pool40 중앙값 | pool40 평균 | test 중앙값 | test 평균 | test p90 | P보다 오차 작은 call | 중앙값 차 (− P) [95% CI] | 표시 |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        rep["table"], rep["verdict"] = {}, {}
        gg, gb = _gpu_of("s9grd"), _gpu_of("s9bu")
        for lv in LV:
            rows = []
            if grd is not None:
                for n in (f"G_{lv}", f"MD40_{lv}", f"MD_{lv}", f"M_{lv}", f"P_{lv}", f"L_{lv}", f"S{10 - lv // 10}"):
                    if n in grd:
                        rows.append(_row(grd, n, lv, gg, pool))
            if bu is not None and f"MBU_{lv}" in bu:
                bpool = {f"MBU_{lv}": bsel["mse"][f"MBU{bsel['chosen_n']}_{lv}"]} if bsel else None
                rows.append(_row(bu, f"MBU_{lv}", lv, gb, bpool))
            for r in rows:
                Lr.append(_fmt_row(lv, r))
            rep["table"][lv] = rows
            g = next((r for r in rows if r["name"] == f"G_{lv}"), None)
            p = next((r for r in rows if r["name"] == f"P_{lv}"), None)
            if g and p and "pool40_median" in g and "pool40_median" in p:
                v = ("합산 예측이 원인" if g["test_median"] < p["test_median"] else "과적합" if g["pool40_median"] < p["pool40_median"] else "탐색 범위 문제")
                rep["verdict"][lv] = v
        if rep["verdict"]:
            Lr += ["", "G 판정(중앙값 점추정; test에서 P보다 작으면 '합산 예측이 원인', 아니고 pool 40에서만 작으면 '과적합', 둘 다 아니면 '탐색 범위 문제'): "
                   + ", ".join(f"{lv}% {v}" for lv, v in rep["verdict"].items()) + "."]
    else:
        Lr.append("(test 평가 대기 중)")
    # ---- 2. M-BU
    Lr += ["", "### 2. M-BU (BAC의 Bubbling Union 적용)"]
    if (OUT / "bu_maps.json").exists():
        bm = json.loads((OUT / "bu_maps.json").read_text())
        Lr.append("ℓ(layer, module) = pool 140 call × step 1–8 단일 칸 민감도의 중앙값; U = 상위 n개. M의 DP에 '어떤 layer l′의 MLP를 계산하는 step에서는 U 중 layer < l′인 칸도 계산' "
                  "제약을 넣고 λ를 다시 맞춰 절감 목표를 유지(U가 비면 M과 같음을 확인).")
        for n, v in bm["n"].items():
            Lr.append(f"- n = {n}: U = {', '.join(f'L{l}-{m}' for l, m in v['U'])}; M과 다른 칸 수(M-BU에만 / M에만) "
                      + ", ".join(f"{c['name'].split('_')[1]}% {c['vs_M']['only_MBU']}/{c['vs_M']['only_M']}" for c in v["cfgs"]))
    if bsel:
        Lr += ["", f"n 선택(pool 40 실제 실행, GPU{bsel['gpu']}): 10–50% 중앙값 비(M-BU/M)의 기하평균 "
               + ", ".join(f"n={n} {s:.3f}" for n, s in bsel["score_geomean_median_ratio_vs_M"].items()) + f" → **n = {bsel['chosen_n']}**.", "",
               "실제/예측 오차 비율(pool 40, 평균 MSE / 단일 칸 민감도 합):", "", "| 절감 | M | M-BU n=3 | n=5 | n=9 |", "|---|---|---|---|---|"]
        ra = bsel["actual_over_pred_pool40"]
        for lv in LV:
            Lr.append(f"| {lv}% | {ra[f'M_{lv}']:.2f} | " + " | ".join(f"{ra[f'MBU{n}_{lv}']:.2f}" for n in (3, 5, 9)) + " |")
        rep["bu_select"] = {"score": bsel["score_geomean_median_ratio_vs_M"], "chosen": bsel["chosen_n"], "ratio": ra}
    if bu is None:
        Lr.append("(test 평가 대기 중)")
    # ---- 3. I2
    Lr += ["", "### 3. 8단계 조건부 greedy(I2) 사후 분석"]
    it = i2table()
    Lr += [f"I2는 빈 맵에서 시작했습니다(P/L에서 시작하지 않음). 그래서 'P/L에서 시작했는데 train에서도 나쁘면 구현 문제' 규칙의 전제가 맞지 않습니다. "
           "대신 log에 적힌 train 20 평균이 다시 돌린 값과 같은지로 구현을 점검합니다.", "",
           f"| 절감 | I2 train20 평균 (log, GPU{it['rows'][0]['gpu_logged']}) | I2 train20 평균 (재실행{', GPU' + '+'.join(map(str, it['gpu_rerun'])) if it['gpu_rerun'] else ''}) | I2 train20 중앙값 | "
           f"M / P / L train20 평균 (GPU{'+'.join(map(str, it['gpu_s8tr']))}) | M / P / L train20 중앙값 | I2 test 중앙값 / 평균 | M / P / L test 중앙값 |",
           "|---|---|---|---|---|---|---|---|"]
    for r in it["rows"]:
        Lr.append(f"| {r['level']}% | {f(r['I2_logged_train20_mean'])} | {f(r.get('I2_train20_mean_rerun'))} | {f(r.get('I2_train20_median_rerun'))} | "
                  f"{f(r['M_train20_mean_s8tr'])} / {f(r['P_train20_mean_s8tr'])} / {f(r['L_train20_mean_s8tr'])} | "
                  f"{f(r['M_train20_median_s8tr'])} / {f(r['P_train20_median_s8tr'])} / {f(r['L_train20_median_s8tr'])} | "
                  f"{f(r['I2_test_median'])} / {f(r['I2_test_mean'])} | {f(r['M_test_median'])} / {f(r['P_test_median'])} / {f(r['L_test_median'])} |")
    worse = [r["level"] for r in it["rows"] if r["I2_worse_than_P_and_L_on_train20_mean"]]
    Lr.append("")
    Lr.append(f"train 20 평균에서 I2가 P와 L보다 모두 나쁜 구간: {', '.join(f'{x}%' for x in worse) or '없음'}"
              + ("." if not worse else " (자기 목표에서도 P/L에 짐 = 5%p 묶음 추가의 탐색 실패; 구현 문제인지는 재실행 값 일치로 판단)."))
    if it["gpu_rerun"]:
        d = [abs(r["I2_train20_mean_rerun"] - r["I2_logged_train20_mean"]) / r["I2_logged_train20_mean"] for r in it["rows"]]
        Lr.append(f"log vs 재실행 train 20 평균 상대 차 최대 {max(d) * 100:.2f}% → {'일치(구현 문제 없음)' if max(d) < 0.01 else '불일치: 구현 점검 필요'}.")
    rep["i2"] = it
    # ---- 4. extreme calls
    Lr += ["", "### 4. 극단 call 점검 (부록 지표, 주 지표는 그대로)"]
    sf = OUT / "seedvar.json"
    if sf.exists():
        sv = json.loads(sf.read_text())
        te = tail_entries()
        rows, flagged = [], set()
        for k, ents in te.items():
            if k not in sv["calls"]:
                continue
            v = sv["calls"][k]["v"]
            rs = [e[2] / v for e in ents]
            mr = float(np.median(rs))
            mm = 0.1 <= mr <= 10
            if mm:
                flagged.add(k)
            rows.append({"key": k, "v": v, "n_top5": len(ents), "median_r": mr, "multimodal": mm, "max_err": max(e[2] for e in ents)})
        Lr += [f"test 상위 5% call {len(rows)}개(s9med/s9bu/s9grd의 모든 config 합집합) + {C29}. 노이즈 seed {SEEDS}개 10-step 출력끼리 MSE의 중앙값 = 고유 분산 v. "
               "r = (그 call이 상위 5%에 든 config의 오차) / v의 중앙값. 0.1 ≤ r ≤ 10이면 multimodal.", "",
               "| call | 고유 분산 v | 상위 5%에 든 (평가, config) 수 | 최대 오차 | r 중앙값 | multimodal |", "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: -r["n_top5"]):
            Lr.append(f"| {r['key']} | {r['v']:.2e} | {r['n_top5']} | {r['max_err']:.2e} | {r['median_r']:.2g} | {'예' if r['multimodal'] else '아니오'} |")
        if sv.get("c29_err") and C29 in sv["calls"]:
            v = sv["calls"][C29]["v"]
            errs = [x for n, x in sv["c29_err"]["err"].items() if not n.startswith("S")]
            mr = float(np.median(np.array(errs) / v))
            Lr.append(f"| {C29} (pool) | {v:.2e} | 재사용 config {len(errs)}개 전부 | {max(errs):.2e} | {mr:.2g} | {'예' if 0.1 <= mr <= 10 else '아니오'} |")
            rep["c29"] = {"v": v, "median_r": mr}
        rep["extreme"] = rows
        if flagged:
            Lr += ["", f"부록: multimodal call {len(flagged)}개를 뺀 test 중앙값 / 평균 (주 지표 아님).", "", "| 절감 | config | 전체 중앙값 / 평균 | 제외 후 중앙값 / 평균 |", "|---|---|---|---|"]
            for lv in LV:
                for tag, names in (("s9grd", [f"G_{lv}", f"MD40_{lv}", f"MD_{lv}", f"M_{lv}", f"P_{lv}", f"L_{lv}", f"S{10 - lv // 10}"]), ("s9bu", [f"MBU_{lv}"])):
                    ev = grd if tag == "s9grd" else bu
                    if ev is None:
                        continue
                    for n in names:
                        if n not in ev:
                            continue
                        a = np.array(list(ev[n].values()))
                        b = np.array([x for k, x in ev[n].items() if k not in flagged])
                        Lr.append(f"| {lv}% | {n} | {f(np.median(a))} / {f(a.mean())} | {f(np.median(b))} / {f(b.mean())} |")
    else:
        Lr.append("(대기 중)")
    (OUT / "report.md").write_text("\n".join(Lr) + "\n")
    _wjson(OUT / "report.json", rep)
    print("\n".join(Lr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gpucheck", "worker", "i2table", "bumaps", "report"])
    a = ap.parse_args()
    {"gpucheck": gpucheck, "worker": worker, "i2table": i2table, "bumaps": bumaps, "report": report}[a.cmd]()
