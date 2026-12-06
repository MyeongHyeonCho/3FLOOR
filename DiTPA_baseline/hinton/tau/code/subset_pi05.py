"""exp5 state-aware profile (pi0.5-LIBERO, offline): every whole-step reuse subset S of steps 1..9 (512 incl. dense),
measured in the state that S itself produces (user request 12-06: the DiTPA profile measures each step alone, while a
schedule reuses several steps, so step k then reuses the last *computed* step and starts from an x_t that earlier reuses
already moved).

Per saved call (exp2 observations, results/split.json train 140 + test 140, collected under dense rollouts) and subset S:
  mse[S]      action MSE (normalized 50x7) of the chunk with S reused vs the dense chunk (same prefix and noise)
  cos[S, k]   for k in S: mean over the 36 (layer, attn|mlp) cells of the FP32 cosine between the output actually
              used (cache = last computed step's output) and the output the cell has when the whole step k is
              computed from the same x_t (the compute sibling in the tree below, so no extra compute).
For S = {k}, cos[S, k] is the dense adjacent-step cosine s_k and mse[S] the single-step-skip MSE of DiTPA.

The subsets form a binary tree over steps 1..9 (compute / reuse); each tree node runs one denoising step, so shared
prefixes are computed once (511 computed + 511 reused step evaluations per batch). Checks on the first batch: the tree's dense
leaf and the leaf of {1,2,3,4} equal X.denoise without / with the x2core static plan (torch.equal).

  python subset_pi05.py --out results/pi-libero/subsets/subsets_pi05.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP2 = HERE.parent / "exp2_module_reuse"
sys.path.insert(0, str(EXP2))
import x2core as X  # noqa: E402

B = 8
N = 10
SUBS = [frozenset(c) for r in range(N) for c in itertools.combinations(range(1, N), r)]   # 512, dense first
IDX = {s: i for i, s in enumerate(SUBS)}


class Shadow:
    """Replaces x2core._branch while the tree runs: reuse = return the cache (last computed step), compute = refresh it."""

    def __init__(self):
        self.cache = {}
        self.reuse = False
        self.n_reused = 0
        self.orig = X._branch

    def branch(self, mod, k, l, mname, u, compute, raw=None):
        key = (l, mname)
        if self.reuse:
            self.n_reused += 1
            return self.cache[key]
        out = compute()
        self.cache[key] = out
        return out


def cell_cos(a, b):
    a, b = a.float().flatten(1), b.float().flatten(1)
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


def one_step(policy, ps, x, k, sh: Shadow):
    """Body of X.denoise for a single step k (same ops, same order)."""
    prefix_pad_masks, pkv = ps
    dt = -1.0 / N
    X.CTX.manual_step = True
    X.CTX.num_steps = N
    X.CTX.step = k
    try:
        t = torch.tensor(1.0 + k * dt, dtype=torch.float32, device=x.device).expand(x.shape[0])
        v = policy.model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv, x_t=x, timestep=t)
    finally:
        X.CTX.manual_step = False
    return x + dt * v


def tree(policy, ps, noise, base):
    """Returns {subset: (x_final, {k: cos per sample})} for all 512 subsets."""
    sh = Shadow()
    X._branch = sh.branch
    X.set_plan(active=True)
    out = {}
    try:
        sh.cache, sh.reuse = {}, False
        x0 = one_step(policy, ps, noise.clone(), 0, sh)

        def rec(k, x, cache, chosen, coss):
            if k == N:
                out[frozenset(chosen)] = (x, coss)
                return
            # compute sibling first: its fresh outputs at step k (same x_t) give the in-state cosine of the reuse sibling
            sh.cache, sh.reuse = dict(cache), False
            xc = one_step(policy, ps, x, k, sh)
            fresh = sh.cache
            c_k = torch.stack([cell_cos(cache[key], fresh[key]) for key in sorted(fresh)]).mean(0)
            rec(k + 1, xc, fresh, chosen, coss)
            sh.cache, sh.reuse, sh.n_reused = dict(cache), True, 0
            xr = one_step(policy, ps, x, k, sh)
            if sh.n_reused != 2 * X.N_LAYERS:
                raise RuntimeError(f"step {k}: {sh.n_reused} reused cells")
            rec(k + 1, xr, sh.cache, chosen + [k], {**coss, k: c_k})

        rec(1, x0, sh.cache, [], {})
    finally:
        X._branch = sh.orig
        X.set_plan(active=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--limit", type=int, default=None, help="calls per split (smoke test)")
    a = ap.parse_args()
    split = json.loads((EXP2 / "results/split.json").read_text())
    X.set_determinism()
    policy, *_ = X.build_policy()
    gpu = torch.cuda.get_device_name(0)
    ents = [(s, e) for s in a.splits for e in split[s]]
    if a.limit:
        ents = [(s, e) for s in a.splits for e in split[s][:a.limit]]
    mse = np.full((len(SUBS), len(ents)), np.nan)
    cos = np.full((len(SUBS), N, len(ents)), np.nan)
    checks = {}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(ents), B):
            chunk = ents[i:i + B]
            ins, noises = [], []
            for _, e in chunk:
                inp, noise, _ = X.load_call(e)
                ins.append(X.unpack_batch(inp))
                noises.append(noise)
            batch, noise = X.collate(ins), torch.cat(noises).cuda()
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            base_x = X.denoise(policy, ps, noise.clone())
            base = X.chunk_from_x(base_x)
            res = tree(policy, ps, noise, base)
            if i == 0:
                X.set_plan(plan=[(k, l, m) for k in (1, 2, 3, 4) for l in range(X.N_LAYERS) for m in X.MODULES])
                ref = X.denoise(policy, ps, noise.clone())
                X.set_plan(active=False)
                checks = {"tree_dense_equal_denoise": bool(torch.equal(res[frozenset()][0], base_x)),
                          "tree_1234_equal_static_plan": bool(torch.equal(res[frozenset({1, 2, 3, 4})][0], ref))}
                print(json.dumps(checks), flush=True)
                if not all(checks.values()):
                    raise SystemExit(f"tree path differs from x2core: {checks}")
            for s, (x, cs) in res.items():
                j = IDX[s]
                mse[j, i:i + len(chunk)] = X.mse(X.chunk_from_x(x), base).cpu().numpy()
                for k, v in cs.items():
                    cos[j, k, i:i + len(chunk)] = v.cpu().numpy()
            print(f"[{time.strftime('%H:%M:%S')}] {i + len(chunk)}/{len(ents)} calls, {time.time() - t0:.0f}s", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, mse=mse, cos=cos, subsets=np.array([[int(k in s) for k in range(N)] for s in SUBS], np.int8),
                        split=np.array([s for s, _ in ents]), files=np.array([e["file"] for _, e in ents]),
                        idx=np.array([e["idx"] for _, e in ents]))
    meta = {"gpu": gpu, "mode": "eager, offline driver (x2core), subset tree with shared prefixes, batch 8",
            "calls": {s: sum(1 for ss, _ in ents if ss == s) for s in a.splits}, "subsets": len(SUBS), "checks": checks,
            "wall_s": round(time.time() - t0, 1), "npz": a.out.name,
            "layout": "mse[subset, call]; cos[subset, step, call] (NaN unless step in subset); subsets[subset, step] = 1 "
                      "if reused; subset 0 = dense (mse 0)"}
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
