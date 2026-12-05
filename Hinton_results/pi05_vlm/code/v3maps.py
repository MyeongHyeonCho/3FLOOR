"""exp4 V3: small VLM reuse maps (late layers) on TEST calls, compared with exp2 expert reuse / step reduction at the
same per-call MAC saving, and with call skipping (chunk extension).

Maps (fixed 2026-12-05 ~23:00 from the TRAIN single-cell sensitivity, before any test call was run): cells ranked by
median c-1 error per GMAC, layer 17 excluded (dead compute, counted separately), attn cells with fresh k/v:
  VA = 16 mlp, 16 attn                           (109 GMAC per reused call)
  VB = VA + 14 mlp, 15 mlp                       (304)
  VC = VB + 15 attn, 14 attn                     (328)
  VD = VC + 2 attn, 2 mlp                        (438)
Source of reused values: the previous call (c-1, schedule "reuse every other call") or two calls back (c-2, second
reuse in a row). Expert configs (exp2, same test calls): M_20 / M_40 (cell maps), S8 / S6 (10 -> 8 / 6 steps).
Combination: VA (c-1) + M_40. Call skipping: execute the previous chunk's actions 10-19 (n_action_steps 20).
Error = action MSE vs full compute (same call, same noise, same batch): chunk 50 x 7 and executed first 10.

    python v3maps.py   -> results/maps.json
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

import v1
import v4core as V4

X = V4.X
VMAPS = {
    "VA": [(16, "mlp"), (16, "attn")],
    "VB": [(16, "mlp"), (16, "attn"), (14, "mlp"), (15, "mlp")],
    "VC": [(16, "mlp"), (16, "attn"), (14, "mlp"), (15, "mlp"), (15, "attn"), (14, "attn")],
    "VD": [(16, "mlp"), (16, "attn"), (14, "mlp"), (15, "mlp"), (15, "attn"), (14, "attn"), (2, "attn"), (2, "mlp")],
}
EXPERT = ("M_20", "M_40")
STEPS = (8, 6)
MAPDIR = V4.E.parent / "thor_release" / "maps"


def plan_of(name):
    d = json.loads((MAPDIR / f"{name}.json").read_text())
    return [(int(k), int(l), m) for k, ls in d["map"].items() for l, ms in ls.items() for m in ms], d["saved_nominal"]


def main():
    policy = v1.load_policy()
    mt = V4.mac_table(policy)
    lay = mt["vlm_layer"]
    tot = mt["total"]

    def vmac(cells):
        return sum(lay["mlp"] if m == "mlp" else lay["attn"] - lay["kv"] for _, m in cells)

    trip = v1.entries("test")
    bl = v1.batches(trip)
    res = {"keys": [], "suite": [], "err": {}, "exec": {}, "saved_total": {}}
    cfg_sav = {}
    for v, cells in VMAPS.items():
        for s in ("c1", "c2"):
            cfg_sav[f"{v}_{s}"] = vmac(cells) / tot
    plans = {}
    for e in EXPERT:
        plans[e], sv = plan_of(e)
        cfg_sav[e] = sv * mt["expert"] / tot
    for n in STEPS:
        cfg_sav[f"S{n}"] = (1 - n / 10) * mt["expert"] / tot
    cfg_sav["VA_c1+M_40"] = cfg_sav["VA_c1"] + cfg_sav["M_40"]
    cfg_sav["skip_call"] = 1.0
    for k in cfg_sav:
        res["err"][k], res["exec"][k] = [], []
    t0 = time.time()
    with torch.inference_mode():
        for bi, ts in enumerate(bl):
            batch, noise = v1.load([t[0] for t in ts])
            b1, n1 = v1.load([t[1] for t in ts])
            b2, _ = v1.load([t[2] for t in ts])
            ps, _, _ = V4.prefix(policy, batch)
            base = V4.act(policy, ps, noise)
            ps1, r1, _ = V4.prefix(policy, b1, record=True)
            a1 = V4.act(policy, ps1, n1)
            _, r2, _ = V4.prefix(policy, b2, record=True)
            n = len(ts)

            def put(name, out):
                res["err"][name] += v1.mse(out, base).tolist()
                res["exec"][name] += v1.mse(out, base, 10).tolist()

            for v, cells in VMAPS.items():
                for s, src in (("c1", r1), ("c2", r2)):
                    p, _, _ = V4.prefix(policy, batch, reuse=cells, kv="fresh", src=src)
                    put(f"{v}_{s}", V4.act(policy, p, noise))
            for e in EXPERT:
                X.set_plan(plan=plans[e])
                out = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
                X.set_plan(active=False)
                put(e, out)
            for st in STEPS:
                X.set_plan(active=True)
                out = X.chunk_from_x(X.denoise(policy, ps, noise.clone(), num_steps=st))
                X.set_plan(active=False)
                put(f"S{st}", out)
            p, _, _ = V4.prefix(policy, batch, reuse=VMAPS["VA"], kv="fresh", src=r1)
            X.set_plan(plan=plans["M_40"])
            out = X.chunk_from_x(X.denoise(policy, p, noise.clone()))
            X.set_plan(active=False)
            put("VA_c1+M_40", out)
            res["exec"]["skip_call"] += v1.mse(a1[:, 10:20], base, 10).tolist()
            res["err"]["skip_call"] += [float("nan")] * n
            res["keys"] += [f"{t[0]['file'][:-3]}_c{t[0]['call']}" for t in ts]
            res["suite"] += [t[0]["suite"] for t in ts]
            del r1, r2
            torch.cuda.empty_cache()
            V4.status(f"V3 maps batch {bi + 1}/{len(bl)} ({len(res['keys'])}/{len(trip)} test calls, {time.time() - t0:.0f}s)")
    res["saved_total"] = cfg_sav
    res["vlm_cells"] = {k: [list(c) for c in v] for k, v in VMAPS.items()}
    res["summary"] = {k: {"saved_total": cfg_sav[k], "err_median": float(np.nanmedian(res["err"][k])) if k != "skip_call" else None,
                          "err_mean": float(np.nanmean(res["err"][k])) if k != "skip_call" else None,
                          "exec_median": float(np.nanmedian(res["exec"][k])), "exec_mean": float(np.nanmean(res["exec"][k]))}
                      for k in cfg_sav}
    (V4.E / "results" / "maps.json").write_text(json.dumps(res, indent=1))
    V4.status("V3 maps DONE: " + "; ".join(f"{k} sav {v['saved_total'] * 100:.1f}% med {v['err_median'] if v['err_median'] is None else format(v['err_median'], '.1e')} exec {v['exec_median']:.1e}"
                                         for k, v in res["summary"].items()))


if __name__ == "__main__":
    main()
