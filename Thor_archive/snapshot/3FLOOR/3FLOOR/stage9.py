"""Stage 9 (user request 2026-12-05 ~16:40: "중앙값 목표로 한 번 더 돌려봐, 그 다음에는 greedy"): median-objective maps,
then an exact one-cell-at-a-time greedy on the same objective. Neither step uses the 140 test calls for selection.

    python stage9.py medmaps         # CPU score + GPU: MD maps (median over the 140 stage-8 pool calls) -> ONE test evaluation
    python stage9.py greedy [--handover-min N]
                                     # GPU: exact greedy on 40 pool calls (median objective), resumable per round;
                                     #      then train-40 errors of every map and ONE test evaluation
    python stage9.py report          # CPU: results/stage9/report.md (appended to SUMMARY.md by summary.py)

Rules fixed before any stage-9 number was seen:
  step 1 (MD): score = per-cell MEDIAN over the 140 stage-8 pool calls of the single-cell sensitivity already measured in
          stage 8 (no new selection measurement); same score / MAC per-(layer, module) DP, lambda bisection and guards as M
          (steps 0 and 9 computed, run limit c = 2). One test evaluation (tag s9med), references re-run in the same units.
  step 2 (G): objective = MEDIAN over 40 pool calls (the first 20 per suite of results/stage8/pool_split.json) of the
          per-call action MSE against the 10-step no-reuse output. Every round measures, with real forward passes, every
          guard-feasible cell not yet reused (current map + that cell; the run restarts at that cell's step from the
          current map's stored state, checked equal to a full run before round 1) and adds ONE cell: the smallest
          max(d_median, 0) / saved(cell), ties -> larger saved, then smaller d_median. Stop when saved >= 50 %; the map
          at the first round reaching 10/20/30/40/50 % is the G map of that level.
          Controls in the same test units: MD40 (DP with the median over the same 40 calls) separates search from data,
          MD (step 1) and S/M/P/L. One test evaluation (tag s9grd). Reported whatever the result.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import analyze as A
import ladder as L
import stage8 as S8
import x2core as X

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "stage9"
STATE = OUT / "greedy_state.json"
LV = [10, 20, 30, 40, 50]
TARGETS = [lv / 100 for lv in LV]


def _wjson(f: Path, obj):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.rename(f)


# ----------------------------------------------------------------------------------------------------- step 1 (MD)
def greedy_calls():
    pc = S8.pool_calls()
    return [c for c in pc if c["suite"] == "libero_spatial"][:20] + [c for c in pc if c["suite"] == "libero_10"][:20]


def md_score(keys=None):
    u = A.load_units("s8pool")
    s = u["sens"]                                            # [n, k, l, m]
    if keys is not None:
        idx = [i for i, k in enumerate(u["keys"]) if k in set(keys)]
        assert len(idx) == len(set(keys)), (len(idx), len(keys))
        s = s[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # k = 0, 9 are all-NaN (not reusable)
        return np.nanmedian(s, 0), s.shape[0]


def md_cfgs(prefix="MD", keys=None):
    sc, n = md_score(keys)
    out = []
    for lv in LV:
        p = S8.map_c(sc, lv / 100, 2)
        if p:
            out.append(S8.cfg(f"{prefix}_{lv}", prefix, p, score=f"median single-cell sens over {n} pool calls"))
    return out


def medmaps():
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = md_cfgs()
    _wjson(OUT / "configs_md.json", cfgs)
    A.gpu_gate.status(f"stage9 MD maps (median over 140 pool calls): {[(c['name'], len(c['plan']), round(c['saved_nominal'], 4)) for c in cfgs]} "
                      "-> one test evaluation (refs re-run in the same units)")
    A.eval_configs(S8.split()["test"], cfgs + S8.ref_cfgs(), "s9med", stage="stage9")


# ----------------------------------------------------------------------------------------------------- step 2 (G)
def _wait(tag, handover_min, samples=3):
    """GPU gate before each round (rounds use one sample: ~3 s instead of ~13 s, 180 rounds). With handover_min (GPU1 run),
    give up after that many minutes of waiting: the state is saved every round, the chain then resumes on GPU0
    (memory-only gate)."""
    t0, waited = time.time(), False
    while True:
        ok, st = A.gpu_gate.is_idle(samples=samples)
        if ok:
            if waited:
                A.gpu_gate.status(f"{tag}: GPU{A.gpu_gate.GPU} idle again -> resume")
            return
        others = ", ".join(f"{p['user']}:{p['mem_mb']}MB" for p in st["other_procs"]) or "none"
        if handover_min is not None and time.time() - t0 >= handover_min * 60:
            A.gpu_gate.status(f"{tag}: GPU{A.gpu_gate.GPU} still busy after {handover_min} min (util {st['util_excl_self']}%, "
                              f"free {st['free_incl_self_mb']} MB; {others}) -> hand over (state saved)")
            sys.exit(3)
        A.gpu_gate.status(f"{tag}: WAIT - GPU{A.gpu_gate.GPU} not idle (util {st['util_excl_self']}% excl. self, free "
                          f"{st['free_incl_self_mb']} MB); other procs: {others}; re-check in {A.gpu_gate.RECHECK_S // 60} min")
        waited = True
        time.sleep(A.gpu_gate.RECHECK_S)


def feasible(cur):
    return [(k, l, m) for k in L.KS for l in range(L.NL) for m in L.MODS
            if (k, l, m) not in cur and L.max_run({kk for kk, ll, mm in cur if (ll, mm) == (l, m)} | {k}) <= L.C]


class Runner:
    def __init__(self, policy, ents):
        import torch
        self.torch, self.policy, self.data = torch, policy, []
        with torch.inference_mode():
            for b in A.batches(ents):
                batch, noise = S8.load_batch_pool(b)
                ps = X.prefix_state(policy, batch)
                X.set_plan(active=True)
                base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
                self.data.append((ps, noise, base))
        X.set_plan(active=False)
        self.n = sum(d[1].shape[0] for d in self.data)

    def full(self, cfg):
        """per-call MSE of a config (plan or step reduction), full runs from step 0."""
        torch = self.torch
        errs = []
        with torch.inference_mode():
            for ps, noise, base in self.data:
                if cfg.get("family") == "S":
                    X.set_plan(active=True)
                    out = X.denoise(self.policy, ps, noise.clone(), num_steps=cfg["steps"])
                else:
                    X.set_plan(plan=[tuple(c) for c in cfg["plan"]])
                    out = X.denoise(self.policy, ps, noise.clone())
                errs.append(X.mse(X.chunk_from_x(out), base))
        X.set_plan(active=False)
        return torch.cat(errs).cpu().numpy()

    def round(self, cur, cands):
        """per-call MSE of `cur` and of `cur + c` for every candidate c; candidate runs restart at c's step k from the
        stored state of the `cur` run (x_k and every branch output of step k-1 = the reuse cache entering step k)."""
        torch = self.torch
        E = np.zeros((len(cands), self.n), np.float64)
        cur_e, off = [], 0
        with torch.inference_mode():
            for ps, noise, base in self.data:
                b = noise.shape[0]
                store = {}
                X.set_plan(plan=list(cur), store=store)
                xf, xs = X.denoise(self.policy, ps, noise.clone(), keep_x=True)
                cur_e.append(X.mse(X.chunk_from_x(xf), base).cpu().numpy())
                Et = torch.empty(len(cands), b, device=noise.device)
                for i, (k, l, m) in enumerate(cands):
                    X.set_plan(plan=list(cur) + [(k, l, m)])
                    X.CTX.cache = {(ll, mm): store[(k - 1, ll, mm)] for ll in range(L.NL) for mm in L.MODS}
                    out = X.denoise(self.policy, ps, xs[k].clone(), start_step=k)
                    Et[i] = X.mse(X.chunk_from_x(out), base)
                E[:, off:off + b] = Et.double().cpu().numpy()
                off += b
                del store, xs, Et
        X.set_plan(active=False)
        return np.concatenate(cur_e).astype(np.float64), E


def _check(run):
    """incremental (restart at step k) vs full runs, on a non-empty map (M_10) and 3 cells at different steps."""
    q4 = {c["name"]: c for c in json.loads((RES / "q4_configs.json").read_text())}
    cur = {tuple(c) for c in q4["M_10"]["plan"]}
    cf = feasible(cur)
    cands = [next(c for c in cf if c[0] == k) for k in (2, 5, 8)]
    cur_e, E = run.round(cur, cands)
    full_cur = run.full({"plan": sorted(cur)})
    out = {"cur": "M_10", "cands": [list(c) for c in cands],
           "cur_max_abs_diff": float(np.abs(cur_e - full_cur).max()), "cur_max_rel_diff": float((np.abs(cur_e - full_cur) / np.maximum(full_cur, 1e-30)).max())}
    rel = []
    for i, c in enumerate(cands):
        f = run.full({"plan": sorted(cur | {c})})
        rel.append(float((np.abs(E[i] - f) / np.maximum(f, 1e-30)).max()))
    out["cand_max_rel_diff"] = rel
    out["bit_equal"] = bool(out["cur_max_abs_diff"] == 0 and max(rel) == 0)
    return out


def greedy(handover_min=None):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {"cur": [], "log": [], "maps": {}, "check": None, "done": False,
                                                               "calls": [A.key(e) for e in greedy_calls()]}
    if not st["done"] or not (OUT / "greedy_train40.json").exists():
        _wait("stage9 greedy (load)", handover_min)
        X.set_determinism()
        policy, *_ = X.build_policy()
        run = Runner(policy, greedy_calls())
    if not st["done"]:
        if st["check"] is None:
            st["check"] = {**_check(run), "gpu": A.gpu_gate.GPU}
            A.gpu_gate.status(f"stage9 greedy: incremental-vs-full check {st['check']}")
            if max(st["check"]["cand_max_rel_diff"] + [st["check"]["cur_max_rel_diff"]]) > 1e-3:
                _wjson(STATE, st)
                raise SystemExit("stage9 greedy: incremental run differs from the full run (> 1e-3 relative) - stop")
            _wjson(STATE, st)
        cur = {tuple(c) for c in st["cur"]}
        while X.saved_fraction(sorted(cur)) < TARGETS[-1] - 1e-9:
            r = len(st["log"]) + 1
            _wait(f"stage9 greedy round {r}", handover_min, samples=1)
            t0 = time.time()
            cands = feasible(cur)
            cur_e, E = run.round(cur, cands)
            med_cur = float(np.median(cur_e))
            med = np.median(E, 1)
            sv = np.array([X.saved_fraction([c]) for c in cands])
            marg = med - med_cur
            i = min(range(len(cands)), key=lambda j: (max(marg[j], 0.0) / sv[j], -sv[j], marg[j]))
            cur.add(cands[i])
            saved = X.saved_fraction(sorted(cur))
            st["log"].append({"round": r, "cell": list(cands[i]), "saved": saved, "cells": len(cur), "train_median": float(med[i]),
                              "train_mean": float(E[i].mean()), "train_p90": float(np.percentile(E[i], 90)), "d_median": float(marg[i]),
                              "n_neg_or_zero": int((marg <= 0).sum()), "candidates": len(cands), "s": round(time.time() - t0, 1),
                              "gpu": A.gpu_gate.GPU})
            for lv, t in zip(LV, TARGETS):
                if saved >= t - 1e-9 and str(lv) not in st["maps"]:
                    st["maps"][str(lv)] = [list(c) for c in sorted(cur)]
                    A.gpu_gate.status(f"stage9 greedy: G_{lv} fixed at round {r} ({len(cur)} cells, saved {saved:.4f}, "
                                      f"train-40 median {med[i]:.2e}, mean {E[i].mean():.2e})")
            st["cur"] = [list(c) for c in sorted(cur)]
            _wjson(STATE, st)
            if r % 5 == 0 or r == 1:
                A.gpu_gate.status(f"stage9 greedy round {r}: saved {saved:.3f}/0.50, {len(cands)} candidates, {st['log'][-1]['s']:.0f}s "
                                  f"(GPU{A.gpu_gate.GPU}), train-40 median {med[i]:.2e}")
        st["done"] = True
        _wjson(STATE, st)
    if not (OUT / "greedy_train40.json").exists():
        # train-40 errors of every map (same calls, same runner): does the greedy beat DP on its own objective?
        cfgs = all_cfgs(st)
        tr = {c["name"]: run.full(c).tolist() for c in cfgs}
        _wjson(OUT / "greedy_train40.json", {"keys": st["calls"], "mse": tr, "gpu": A.gpu_gate.GPU})
        del run, policy
        torch.cuda.empty_cache()
    cfgs = all_cfgs(st)
    _wjson(OUT / "configs_greedy.json", [c for c in cfgs if c["family"] in ("G", "MD40")])
    A.gpu_gate.status(f"stage9 greedy maps {[(c['name'], len(c['plan']), round(c['saved_nominal'], 4)) for c in cfgs if c['family'] == 'G']} "
                      "-> one test evaluation (MD40/MD/S/M/P/L re-run in the same units)")
    A.eval_configs(S8.split()["test"], cfgs, "s9grd", stage="stage9")


def all_cfgs(st):
    g = [S8.cfg(f"G_{lv}", "G", st["maps"][str(lv)]) for lv in LV if str(lv) in st["maps"]]
    return g + md_cfgs("MD40", st["calls"]) + md_cfgs() + S8.ref_cfgs()


# ----------------------------------------------------------------------------------------------------- report
def _ci_median_diff(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, (B, n))
    d = np.median(a[idx], 1) - np.median(b[idx], 1)
    return float(np.median(a) - np.median(b)), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def _table(tag, new_prefix, others):
    te = S8.per_call(tag)
    Lr = [f"test 140 calls, 1회 평가 ({A.gpu_note(tag)}, eager).", "",
          f"| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | {new_prefix}가 이 config보다 오차 작은 call 비율 | 중앙값 차 ({new_prefix} − 이 config) [95% CI] |",
          "|---|---|---|---|---|---|---|---|"]
    rows = S8._cmp_rows(tag, {lv: [o.format(lv=lv, s=10 - lv // 10) for o in others] for lv in LV}, new_prefix)
    out = []
    for r in rows:
        w = "" if r["new_wins"] is None else f"{r['new_wins'] * 100:.0f}%"
        ci = ""
        if r["new_wins"] is not None:
            keys = sorted(te[f"{new_prefix}_{r['level']}"])
            a = np.array([te[f"{new_prefix}_{r['level']}"][k] for k in keys])
            b = np.array([te[r["name"]][k] for k in keys])
            d, c = _ci_median_diff(a, b)
            r["median_diff"], r["median_diff_ci"] = d, c
            ci = f"{d:+.1e} [{c[0]:+.1e}, {c[1]:+.1e}]"
        Lr.append(f"| {r['level']}% | {r['name']} | {S8._f(r['median'])} | {S8._f(r['mean'])} | {S8._f(r['p90'])} | "
                  f"{r['top5pct_share'] * 100:.0f}% | {w} | {ci} |")
        out.append(r)
    return Lr, out


def _done(tag):
    return all((A.UNITS / f"{tag}_{A.key(b[0])}.json").exists() for b in A.batches(S8.split()["test"]))


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {}
    Lr = ["## 9단계 중앙값 목표 + 정확한 greedy (사용자 요청 12-05 16:40)", "",
          "선택에는 test 140 call을 쓰지 않았습니다(8단계 pool만 사용). 규칙은 `stage9.py` 머리말에 실행 전에 적어 두었습니다.", ""]
    Lr += ["### 1. 중앙값 목표 맵 (MD)",
           "점수 = 8단계 pool 140 call(test와 episode가 겹치지 않음)에서 이미 잰 칸별 단일 칸 민감도의 **중앙값**. "
           "M과 같은 점수/MAC DP·guard(step 0·9 계산, 연속 2칸). 새 선택 측정 없음.", ""]
    if (OUT / "configs_md.json").exists() and _done("s9med"):
        t, rows = _table("s9med", "MD", ["M_{lv}", "P_{lv}", "L_{lv}", "S{s}"])
        Lr += t
        rep["md"] = rows
    else:
        Lr.append("(진행 중)")
    Lr += ["", "### 2. 정확한 greedy (G, 목표 = 중앙값)"]
    if STATE.exists():
        st = json.loads(STATE.read_text())
        lg = st["log"]
        gp = sorted({r["gpu"] for r in lg})
        Lr.append(f"선택 call: pool 140 중 suite별 앞 20개 = 40 call. 매 round 가능한 칸 전부를 실제로 돌려(현재 맵 + 그 칸) 40 call 오차 중앙값의 "
                  f"증가/절감이 가장 작은 칸 1개를 추가. round {len(lg)}회, 합계 {sum(r['s'] for r in lg) / 3600:.1f} h (GPU{'+'.join(map(str, gp))}, eager"
                  f"{', GPU0은 sbkim 작업과 경합' if 0 in gp else ''}). 증분 실행 확인(현재 맵의 step k 상태에서 재시작 = 전체 실행): "
                  f"{'비트 동일' if st['check'] and st['check']['bit_equal'] else st['check']}.")
        rep["greedy_rounds"] = len(lg)
    if (OUT / "greedy_train40.json").exists():
        tr = json.loads((OUT / "greedy_train40.json").read_text())
        m = tr["mse"]
        Lr += ["", f"선택에 쓴 40 call에서의 오차 (GPU{tr['gpu']}, eager): greedy가 자기 목표에서 DP(MD40)를 이기는지 = 탐색 점검.", "",
               "| 절감 | G 중앙값 | MD40 중앙값 | MD 중앙값 | M 중앙값 | P 중앙값 | G 평균 | MD40 평균 | M 평균 |", "|---|---|---|---|---|---|---|---|---|"]
        rep["train40"] = {}
        for lv in LV:
            g = lambda n: (np.median(m[n]), np.mean(m[n])) if n in m else (None, None)
            row = {n: g(f"{n}_{lv}") for n in ("G", "MD40", "MD", "M", "P")}
            rep["train40"][lv] = {n: {"median": v[0], "mean": v[1]} for n, v in row.items()}
            Lr.append(f"| {lv}% | " + " | ".join(S8._f(row[n][0]) for n in ("G", "MD40", "MD", "M", "P")) + " | "
                      + " | ".join(S8._f(row[n][1]) for n in ("G", "MD40", "M")) + " |")
    if (OUT / "configs_greedy.json").exists() and _done("s9grd"):
        t, rows = _table("s9grd", "G", ["MD40_{lv}", "MD_{lv}", "M_{lv}", "P_{lv}", "L_{lv}", "S{s}"])
        Lr += [""] + t
        rep["g"] = rows
    elif STATE.exists():
        Lr.append("(test 평가 진행 중)")
    else:
        Lr.append("(대기 중)")
    (OUT / "report.md").write_text("\n".join(Lr) + "\n")
    _wjson(OUT / "report.json", rep)
    print("\n".join(Lr))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["medmaps", "greedy", "report"])
    ap.add_argument("--handover-min", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "greedy":
        greedy(a.handover_min)
    else:
        {"medmaps": medmaps, "report": report}[a.cmd]()
