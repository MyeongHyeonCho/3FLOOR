"""Hinton check of the exact options in pi05_reuse_map.py (const_time, drop_empty_cams, trim_lang).
Writes ../results/exact_opts_check.json.

    python check_exact_opts.py [--n 20] [--map ../results/final_map.json] [--mem-cap-gib 10] [--no-compile]

For N saved test calls (exp2 split, both suites), eager, batch 1, same noise:
1) each option alone and all together vs the plain wrapper (== lerobot sample_actions): bit-equal flag, action MSE
   (50 x 7, normalized), max |diff|, prefix tokens.
2) the final map with and without all options (difference between the two, and each vs the 10-step reference).
3) compile (max-autotune) with map + all options: runs, repeat calls identical, MSE vs eager.
Reference noise levels measured earlier in exp2 (same GPU): bf16 batch-shape noise 2.6e-5, compile vs eager 7.9e-5.
No timing here (latency is measured on Thor).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import x2core as X  # noqa: E402
import pi05_reuse_map as R  # noqa: E402
import gpu_gate  # noqa: E402

VARIANTS = ["const_time", "drop_empty_cams", "trim_lang", "all"]


def run(policy, rmap, opts, inp, noise, compile_mode=None):
    R.apply_reuse_map(policy, rmap, compile_mode=compile_mode, exact_opts=opts)
    m = policy.model
    ppm, pkv = m._reuse_prefix_fn(*inp)
    x = m._reuse_expert_fn(ppm, pkv, noise.clone())
    return x.clone(), int(ppm.shape[1])


def cmp(a, b):
    ca, cb = X.chunk_from_x(a), X.chunk_from_x(b)
    return {"bit_equal": bool(torch.equal(a, b)), "mse": float(X.mse(ca, cb)[0]), "max_abs": float((ca - cb).abs().max())}


def summarize(rows):
    mses = np.array([r["mse"] for r in rows])
    return {"n": len(rows), "bit_equal_all": all(r["bit_equal"] for r in rows), "bit_equal_count": sum(r["bit_equal"] for r in rows),
            "mse_mean": float(mses.mean()), "mse_median": float(np.median(mses)), "mse_max": float(mses.max()),
            "max_abs_max": float(max(r["max_abs"] for r in rows))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--map", default=str(HERE.parent / "results/final_map.json"))
    ap.add_argument("--mem-cap-gib", type=float, default=10)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default=str(HERE.parent / "results/exact_opts_check.json"))
    a = ap.parse_args()
    st = gpu_gate.wait_idle("exact-opts check")
    X.set_determinism()
    if a.mem_cap_gib:
        torch.cuda.set_per_process_memory_fraction(a.mem_cap_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
    policy, *_ = X.build_policy()
    rmap = R.load_map(a.map)
    split = json.loads((X.HERE / "results/split.json").read_text())["test"]
    ents = split[:: max(1, len(split) // a.n)][: a.n]
    out = {"conditions": {"gpu": torch.cuda.get_device_name(0), "gpu_state_at_start": st, "batch": 1, "mode": "eager",
                          "calls": [f"{e['suite']}_t{e['task']}_i{e['init']}_c{e['call']}" for e in ents],
                          "reference_noise": {"bf16_batch_shape": 2.6e-5, "compile_vs_eager": 7.9e-5}},
           "map": a.map}
    per = {v: [] for v in VARIANTS}
    per_map, map_vs_ref, mapx_vs_ref, plens = [], [], [], {"plain": set(), "all": set()}
    with torch.inference_mode():
        for e in ents:
            inp_raw, noise, _ = X.load_call(e)
            batch = X.unpack_batch(inp_raw)
            noise = noise.cuda()
            inp = X._inputs(policy, batch)
            ref, pl = run(policy, None, None, inp, noise)
            plens["plain"].add(pl)
            for v in VARIANTS:
                x, pl = run(policy, None, v, inp, noise)
                per[v].append(cmp(x, ref) | {"prefix_tokens": pl})
                if v == "all":
                    plens["all"].add(pl)
            xm, _ = run(policy, rmap, None, inp, noise)
            xmx, _ = run(policy, rmap, "all", inp, noise)
            per_map.append(cmp(xmx, xm))
            map_vs_ref.append(cmp(xm, ref))
            mapx_vs_ref.append(cmp(xmx, ref))
        R.remove_reuse_map(policy)
        out["no_map"] = {v: summarize(per[v]) for v in VARIANTS}
        out["final_map"] = {"all_opts_vs_no_opts": summarize(per_map), "map_vs_10step": summarize(map_vs_ref),
                            "map_all_opts_vs_10step": summarize(mapx_vs_ref)}
        out["prefix_tokens"] = {k: sorted(v) for k, v in plens.items()}
        gpu_gate.status("exact-opts check: eager comparisons done")
        if not a.no_compile:
            try:
                torch._dynamo.config.recompile_limit = 64
                torch._dynamo.reset()
                e0, e1 = ents[0], ents[-1]
                ins = []
                for e in (e0, e1):
                    inp_raw, noise, _ = X.load_call(e)
                    ins.append((X._inputs(policy, X.unpack_batch(inp_raw)), noise.cuda()))
                R.apply_reuse_map(policy, rmap, exact_opts="all")
                eag = [policy.model._reuse_expert_fn(*policy.model._reuse_prefix_fn(*i), n.clone()).clone() for i, n in ins]
                t0 = time.time()
                R.apply_reuse_map(policy, rmap, compile_mode="max-autotune", exact_opts="all")
                m = policy.model
                outs = []
                for rep in range(2):
                    for i, n in ins:
                        ppm, pkv = m._reuse_prefix_fn(*i)
                        outs.append(m._reuse_expert_fn(ppm, pkv, n.clone()).clone())
                torch.cuda.synchronize()
                out["compile_max_autotune_map_all_opts"] = {
                    "ok": True, "compile_and_4_calls_s": time.time() - t0,
                    "repeat_identical": bool(torch.equal(outs[0], outs[2]) and torch.equal(outs[1], outs[3])),
                    "mse_vs_eager": [float(X.mse(X.chunk_from_x(outs[j]), X.chunk_from_x(eag[j]))[0]) for j in range(2)]}
            except Exception as ex:  # noqa: BLE001
                out["compile_max_autotune_map_all_opts"] = {"ok": False, "error": str(ex)[:500]}
            R.remove_reuse_map(policy)
    out["conditions"]["max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    Path(a.out).write_text(json.dumps(out, indent=1))
    s = out["no_map"]["all"]
    c = out.get("compile_max_autotune_map_all_opts", {})
    gpu_gate.status(f"exact-opts check: DONE (all opts vs plain: bit-equal {s['bit_equal_count']}/{s['n']}, MSE mean {s['mse_mean']:.2e} "
                    f"max {s['mse_max']:.2e}; prefix {out['prefix_tokens']}; compile ok {c.get('ok')})")
    print(json.dumps({k: v for k, v in out.items() if k != "conditions"}, indent=1))


if __name__ == "__main__":
    main()
