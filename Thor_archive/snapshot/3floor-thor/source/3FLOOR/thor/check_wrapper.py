"""Checks for pi05_reuse_map.py on saved observations (Hinton). Writes ../results/thor_wrapper_check.json.

    python check_wrapper.py [--map ../results/final_map.json] [--compile]

1) empty map, eager  == lerobot sample_actions (bit-exact expected)
2) map, eager        == exp2 analysis hooks (x2core) with the same cells (bit-exact expected)
3) --compile: map with torch.compile(mode="max-autotune") vs eager (max abs diff, MSE) and compiled latency.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import x2core as X  # noqa: E402
import pi05_reuse_map as R  # noqa: E402
import gpu_gate  # noqa: E402


def map_to_cells(d):
    return [(int(k), int(l), m) for k, ls in d["map"].items() for l, ms in ls.items() for m in ms]


def cells_to_map(cells, num_steps=10):
    mp = {}
    for k, l, m in cells:
        mp.setdefault(str(k), {}).setdefault(str(l), []).append(m)
    return {"num_steps": num_steps, "map": mp, "guards": {"always_compute_steps": [0, num_steps - 1], "max_consecutive_reuse": 2}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=None)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-gate", action="store_true", help="skip the GPU1 idle gate (tiny dry runs only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    st = gpu_gate.gpu_state() if a.no_gate else gpu_gate.wait_idle("thor wrapper check" + (" + compile" if a.compile else ""))
    if a.map:
        rmap = R.load_map(a.map)
    else:  # U_r4 as a stand-in
        rmap = cells_to_map([(k, l, m) for k in (1, 3, 5, 7) for l in range(18) for m in ("attn", "mlp")])
    cells = map_to_cells(rmap)
    X.set_determinism()
    policy, *_ = X.build_policy()
    d = torch.load(X.HERE / "obs/libero_spatial_t0_i0.pt", weights_only=False)
    out = {"map": a.map or "U_r4 stand-in", "map_cells": len(cells), "map_saved_fraction": X.saved_fraction(cells),
           "conditions": {"gpu": "GPU1 RTX PRO 5000", "gpu_state_at_start": st, "batch": 1, "calls": "libero_spatial_t0_i0 calls 0-2"}}
    with torch.inference_mode():
        for j in range(3):
            c = d["calls"][j]
            batch = X.unpack_batch(c["inputs"])
            noise = c["noise"].cuda()
            imgs, im, tok, msk = X._inputs(policy, batch)
            X.set_plan(active=False)
            ref = policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone())
            X.set_plan(plan=cells)
            hooked = policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone())
            X.set_plan(active=False)
            R.apply_reuse_map(policy, None)
            e0 = policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone())
            R.apply_reuse_map(policy, rmap)
            e1 = policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone())
            R.remove_reuse_map(policy)
            out[f"call{j}"] = {"empty_map_equal_lerobot": bool(torch.equal(ref, e0)),
                               "map_equal_x2core_hooks": bool(torch.equal(hooked, e1)),
                               "map_vs_base_mse": float(X.mse(X.chunk_from_x(e1), X.chunk_from_x(ref))[0])}
        if a.compile:
            c = d["calls"][0]
            batch = X.unpack_batch(c["inputs"])
            noise = c["noise"].cuda()
            imgs, im, tok, msk = X._inputs(policy, batch)
            R.apply_reuse_map(policy, rmap)
            eager = policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone()).clone()
            out["compile_modes"] = {}
            for mode in ("max-autotune", "max-autotune-no-cudagraphs"):
                t0 = time.time()
                try:
                    torch._dynamo.reset()
                    R.apply_reuse_map(policy, rmap, compile_mode=mode)
                    outs = [policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone()) for _ in range(4)]
                    comp = outs[-1]
                    same_each_call = all(torch.equal(o, comp) for o in outs[1:])
                    ts = []
                    for _ in range(10):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        policy.model.sample_actions(imgs, im, tok, msk, noise=noise.clone())
                        e1.record()
                        torch.cuda.synchronize()
                        ts.append(e0.elapsed_time(e1))
                    ok_lat, st_lat = gpu_gate.latency_ok()
                    out["compile_modes"][mode] = {
                        "ok": True, "compile_and_4_calls_s": time.time() - t0, "repeat_calls_identical": bool(same_each_call),
                        "max_abs_vs_eager": float((comp - eager).abs().max()),
                        "mse_vs_eager": float(X.mse(X.chunk_from_x(comp), X.chunk_from_x(eager))[0]),
                        "sample_actions_ms_median_10": float(sorted(ts)[5]),
                        "latency_valid": ok_lat, "other_procs_after": [p["user"] for p in st_lat["other_procs"]]}
                except Exception as e:  # noqa: BLE001
                    out["compile_modes"][mode] = {"ok": False, "error": str(e)[:800]}
                R.remove_reuse_map(policy)
            okm = [m for m, v in out["compile_modes"].items() if v["ok"]]
            out["compile"] = {**out["compile_modes"][okm[0]], "mode": okm[0], "compile_s": out["compile_modes"][okm[0]]["compile_and_4_calls_s"]} if okm \
                else {"ok": False, "error": out["compile_modes"]["max-autotune"].get("error", "")}
    p = Path(a.out) if a.out else X.HERE / "results/thor_wrapper_check.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
