"""exp5 D (pi0.5-LIBERO, offline): DiTPA maps vs P_40 and S6 on the exp2 test observations (results/split.json
"test": 140 saved calls, 70 Spatial + 70 LIBERO-10, collected under dense rollouts; disjoint from the calibration
episodes). Per call: action MSE (normalized 50x7) of each condition vs the 10-step dense chunk from the same prefix and
noise, all in one process / GPU. Reports median / mean / p90 and the win rate of D_40 (fraction of calls with a strictly
smaller MSE; ties counted half).

  python offline_d_pi05.py --maps maps/pi-libero --out results/pi05/offline_d.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP2 = HERE.parent / "exp2_module_reuse"
sys.path.insert(0, str(EXP2))
import x2core as X  # noqa: E402

B = 8


def stats(v):
    v = np.asarray(v)
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "p90": float(np.percentile(v, 90))}


def win(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a < b).sum() + 0.5 * (a == b).sum()) / len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    split = json.loads((EXP2 / "results/split.json").read_text())["test"]
    cfgs = {f.stem: {"plan": [tuple(p) for p in json.loads(f.read_text())["plan"]]} for f in sorted(a.maps.glob("ditpa_d*.json"))}
    cfgs["P_40"] = {"plan": [tuple(p) for p in json.loads((EXP2 / "configs_ladder/P_40.json").read_text())["plan"]]}
    cfgs["S6"] = {"steps": 6}
    X.set_determinism()
    policy, *_ = X.build_policy()
    mse = {k: [] for k in cfgs}
    suites = []
    with torch.inference_mode():
        for suite in ("libero_spatial", "libero_10"):
            es = [e for e in split if e["suite"] == suite]
            for i in range(0, len(es), B):
                ents = es[i:i + B]
                ins, noises = [], []
                for e in ents:
                    inp, noise, _ = X.load_call(e)
                    ins.append(X.unpack_batch(inp))
                    noises.append(noise)
                batch, noise = X.collate(ins), torch.cat(noises).cuda()
                ps = X.prefix_state(policy, batch)
                X.set_plan(active=True)
                base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
                for name, c in cfgs.items():
                    if "steps" in c:
                        X.set_plan(active=True)
                        out = X.denoise(policy, ps, noise.clone(), num_steps=c["steps"])
                    else:
                        X.set_plan(plan=c["plan"])
                        out = X.denoise(policy, ps, noise.clone())
                    mse[name] += X.mse(X.chunk_from_x(out), base).cpu().tolist()
                suites += [suite] * len(ents)
                X.set_plan(active=False)
                print(suite, i, flush=True)
    res = {"gpu": torch.cuda.get_device_name(0), "mode": "eager, offline driver (x2core), batch 8",
           "calls": len(suites), "conditions": {}}
    for name, v in mse.items():
        c = cfgs[name]
        saved = (1 - c["steps"] / 10) if "steps" in c else X.saved_fraction(c["plan"])
        res["conditions"][name] = {"saved_nominal": saved, **stats(v),
                                   "by_suite": {s: stats([x for x, ss in zip(v, suites) if ss == s]) for s in set(suites)}}
    for d in [k for k in cfgs if k.startswith("ditpa_")]:
        res[f"{d}_win_rate"] = {o: win(mse[d], mse[o]) for o in ("P_40", "S6") if o in mse}
    res["per_call_mse"] = mse
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_call_mse"}, indent=1))


if __name__ == "__main__":
    main()
