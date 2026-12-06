"""exp5 state-aware profile analysis: which steps each selection rule picks when the profile is measured in the state the
schedule itself produces (subset_pi05.py / th_subsets.py outputs).

  python3 fit_subsets.py [--pairs pi-libero gr00t-libero gr00t-robocasa]

Rules, for every n = 1..N-1 (step 0 always computed):
  ditpa      DiTPA S2 on the single-step profile of the same calls: s_k = cos[{k}, k] = dense adjacent-step cosine
             (episode-weighted mean), candidates
             = top ceil(1.5n) by s_k (all steps when that exceeds N-1), the n with the smallest median mse[{k}].
  seq        DiTPA re-measured in state, greedy: chosen C (|C| = n-1); for each remaining k, s'_k = mean cos[C+{k}, k] (the
             cosine between the cache that step k really uses and what it would compute in that state) and
             m'_k = median mse[C+{k}]; candidates = top max(1, ceil(1.5n)-(n-1)) remaining by s'_k; add the one with the
             smallest m'_k.
  seq_mse    greedy on m'_k only (no cosine filter).
  best       the subset of size n with the smallest median mse (exhaustive; an oracle on the selection calls).
pi0.5: rules use the 140 train calls, MSE is also reported on the 140 test calls (both exp2 saved observations).
GR00T: rules use all calibration calls (in-sample; the same episodes as the DiTPA fit).
Outputs results/<pair>/subsets/fit_subsets.json and a printed table.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = {"pi-libero": 10, "gr00t-libero": 4, "gr00t-robocasa": 4}


def load_pi():
    z = np.load(HERE / "results/pi-libero/subsets/subsets_pi05.npz")
    subs = [frozenset(int(k) for k in np.flatnonzero(r)) for r in z["subsets"]]
    split, files = z["split"], z["files"]
    data = {}
    for part in ("train", "test"):
        m = split == part
        data[part] = dict(mse={s: z["mse"][i, m] for i, s in enumerate(subs)},
                          cos={s: {k: z["cos"][i, k, m] for k in s} for i, s in enumerate(subs)},
                          episode=files[m])
    return data, {}


def load_th(pair):
    work = HERE / "work" / pair / "subsets" / "out"
    calib = HERE / "work" / pair / "calib" / "out"
    mse, cos, ep = {}, {}, []
    check = dict(episodes=0, same_gpu_episodes=0, trace_equal=0, calls=0, single_sha_equal=0, single_mse_equal=0,
                 shadow_equal=0, repeat_equal=0, first_calls=0)
    for f in sorted(work.glob("*.json")):
        r = json.loads(f.read_text())
        check["episodes"] += 1
        old = json.loads((calib / f.name).read_text()) if (calib / f.name).exists() else None
        same = old is not None and old["gpu_uuid"] == r["gpu_uuid"]
        check["same_gpu_episodes"] += same
        if same:
            check["trace_equal"] += old["action_trace_sha256"] == r["action_trace_sha256"]
        for c in r["calls_detail"]:
            ep.append(r["id"])
            if "shadow_equal" in c:
                check["first_calls"] += 1
                check["shadow_equal"] += c["shadow_equal"]
                check["repeat_equal"] += c["repeat_equal"]
            runs = {frozenset(x["S"]): x for x in c["subsets"]}
            for x in c["subsets"]:
                s = frozenset(x["S"])
                mse.setdefault(s, []).append(x["mse"])
                for k in s:     # in-state cosine of reused step k: the run that computes k after the same earlier reuses
                    pre = frozenset(j for j in s if j < k)
                    v = c["cos_adj"][k - 1] if not pre else runs[pre]["cos_if_reused"][str(k)]
                    cos.setdefault(s, {}).setdefault(k, []).append(v)
            if same and old["action_trace_sha256"] == r["action_trace_sha256"]:
                oc = old["calls_detail"][c["call"]]
                for k in range(1, len(oc["mse_skip"]) + 1):
                    x = next(y for y in c["subsets"] if y["S"] == [k])
                    check["calls"] += 1
                    check["single_sha_equal"] += x["sha"] == oc["skip_sha"][k - 1]
                    check["single_mse_equal"] += x["mse"] == oc["mse_skip"][k - 1]
    n = STEPS[pair]
    mse[frozenset()] = [0.0] * len(ep)
    return {"all": dict(mse={s: np.asarray(v) for s, v in mse.items()},
                        cos={s: {k: np.asarray(v) for k, v in d.items()} for s, d in cos.items()} | {frozenset(): {}},
                        episode=np.asarray(ep))}, check


def ep_mean(v, episode):
    """mean over calls -> episodes -> overall (equal episode weight), as in fit_ditpa.py."""
    return float(np.mean([v[episode == e].mean() for e in np.unique(episode)]))


def rules(d, n_steps):
    mse, cos, episode = d["mse"], d["cos"], d["episode"]
    med = {s: float(np.median(v)) for s, v in mse.items()}
    steps = list(range(1, n_steps))
    s1 = {k: ep_mean(cos[frozenset({k})][k], episode) for k in steps}
    out = {"ditpa": [], "seq": [], "seq_mse": [], "best": [], "profile": {"s_k": s1, "mse_skip": {k: med[frozenset({k})] for k in steps}}}
    for n in steps:
        need = min(math.ceil(1.5 * n), n_steps - 1)
        cand = sorted(steps, key=lambda k: -s1[k])[:need]
        out["ditpa"].append(sorted(sorted(cand, key=lambda k: (med[frozenset({k})], k))[:n]))
        out["best"].append(sorted(min((frozenset(c) for c in itertools.combinations(steps, n)), key=lambda s: (med[s], sorted(s)))))
    for name in ("seq", "seq_mse"):
        C, trail = frozenset(), []
        for n in steps:
            rest = [k for k in steps if k not in C]
            sp = {k: ep_mean(cos[C | {k}][k], episode) for k in rest}
            mp = {k: med[C | {k}] for k in rest}
            if name == "seq":
                c = max(1, math.ceil(1.5 * n) - (n - 1))
                cand = sorted(rest, key=lambda k: -sp[k])[:c]
            else:
                cand = rest
            k = min(cand, key=lambda k: (mp[k], k))
            trail.append({"n": n, "added": k, "s_state": {str(q): round(v, 5) for q, v in sp.items()},
                          "mse_state": {str(q): v for q, v in mp.items()}, "candidates": sorted(cand)})
            C = C | {k}
            out[name].append(sorted(C))
        out[name + "_trail"] = trail
    return out, med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=list(STEPS))
    a = ap.parse_args()
    for pair in a.pairs:
        n_steps = STEPS[pair]
        try:
            data, check = load_pi() if pair == "pi-libero" else load_th(pair)
        except FileNotFoundError as e:
            print(pair, "not measured yet:", e)
            continue
        sel = "train" if pair == "pi-libero" else "all"
        res, med = rules(data[sel], n_steps)
        evalm = {p: {s: float(np.median(v)) for s, v in d["mse"].items()} for p, d in data.items()}
        table = []
        for i, n in enumerate(range(1, n_steps)):
            row = {"n": n}
            for r in ("ditpa", "seq", "seq_mse", "best"):
                s = frozenset(res[r][i])
                row[r] = {"steps": res[r][i], "contiguous": res[r][i] == list(range(min(s), max(s) + 1)),
                          **{f"median_mse_{p}": evalm[p][s] for p in evalm}}
            table.append(row)
        # staleness along the DiTPA (1..n) schedules: cosine at step j when 1..j are reused vs alone
        stale = {}
        for j in range(1, n_steps):
            pre = frozenset(range(1, j + 1))
            if pre in data[sel]["cos"] and j in data[sel]["cos"][pre]:
                stale[j] = {"alone": res["profile"]["s_k"][j], "after_1..j-1_reused": ep_mean(data[sel]["cos"][pre][j], data[sel]["episode"])}
        out = {"pair": pair, "selection_calls": sel, "calls": {p: int(len(data[p]["episode"])) for p in data},
               "episodes": {p: int(len(np.unique(data[p]["episode"]))) for p in data}, "checks": check,
               "profile": res["profile"], "table": table, "seq_trail": res["seq_trail"], "seq_mse_trail": res["seq_mse_trail"],
               "staleness_prefix": stale}
        dst = HERE / "results" / pair / "subsets" / "fit_subsets.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"== {pair}: selection on {sel} ({out['calls']} calls, {out['episodes']} episodes) checks {check}")
        for row in table:
            print(f"n={row['n']}: " + " | ".join(
                f"{r} {row[r]['steps']}{'' if row[r]['contiguous'] else '*'} "
                + " ".join(f"{p} {row[r][f'median_mse_{p}']:.2e}" for p in evalm) for r in ("ditpa", "seq", "seq_mse", "best")))
        print("staleness:", {j: (round(v["alone"], 4), round(v["after_1..j-1_reused"], 4)) for j, v in stale.items()})


if __name__ == "__main__":
    main()
