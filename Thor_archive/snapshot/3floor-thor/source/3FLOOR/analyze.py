"""Stage 2 offline analysis on saved observations (fixed noise, no simulator). Eager, GPU1 only, idle-gated per unit.

    python analyze.py split                 # results/split.json  (140 calls / suite, seed 0, 50/50 train/test)
    python analyze.py q2q3 [--q3-n 20]      # Q2 similarity on all split calls, Q3 single-cell sensitivity on q3-n train calls
    python analyze.py q4                    # policy comparison on test calls (needs q2q3 results for M / D)

One unit = one batch of B calls (B = 10, same suite). Before each unit gpu_gate.wait_idle() is called.
Units already done are skipped (per-unit .npz files under results/units/), so every command is resumable.
All comparisons are made inside the same batch composition (bf16 batch-shape numerics, see 00_recon.md).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

import gpu_gate
import x2core as X

RES = X.HERE / "results"
UNITS = RES / "units"
B = 10
Q2_MODS = ("qkv", "core", "o_proj", "mlp")
Q2_METRICS = ("cos_out", "rel_out", "rel_in_mod", "rel_in_raw", "rel_in_own")
STEPS = 10


# ------------------------------------------------------------------------------------------------------- split
def make_split(per_suite=140, seed=0):
    calls = X.load_obs_index()
    rng = random.Random(seed)
    out = {"train": [], "test": [], "per_suite": per_suite, "seed": seed}
    for suite in ("libero_spatial", "libero_10"):
        cs = [c for c in calls if c["suite"] == suite]
        rng.shuffle(cs)
        cs = cs[:per_suite]
        half = len(cs) // 2
        out["train"] += cs[:half]
        out["test"] += cs[half:]
    out["n_available"] = {s: sum(c["suite"] == s for c in calls) for s in ("libero_spatial", "libero_10")}
    (RES / "split.json").write_text(json.dumps(out, indent=1))
    return out


def batches(entries, b=B):
    """Same-suite batches, deterministic order."""
    out = []
    for suite in ("libero_spatial", "libero_10"):
        es = [e for e in entries if e["suite"] == suite]
        out += [es[i:i + b] for i in range(0, len(es), b)]
    return out


def load_batch(entries):
    ins, noises = [], []
    for e in entries:
        inp, noise, _ = X.load_call(e)
        ins.append(X.unpack_batch(inp))
        noises.append(noise)
    return X.collate(ins), torch.cat(noises).cuda()


def key(e):
    return f"{e['file'][:-3]}_c{e['call']}"


# ------------------------------------------------------------------------------------------------------- Q2
class Recorder:
    """Per-sample adjacent-step statistics for every (step, layer, module). Only statistics are kept (no tensors saved)."""

    def __init__(self, bsize):
        self.arr = np.full((bsize, STEPS, X.N_LAYERS, len(Q2_MODS), len(Q2_METRICS)), np.nan, np.float32)
        self.prev = {}
        self.cur = {}

    # sub-module forward hooks (attention internals)
    def hook(self, l, name):
        def f(mod, inp, out):
            if X.CTX.recorder is not self:
                return
            if name == "o_proj":
                self.cur[(l, "core")] = inp[0].detach()
                self.cur[(l, "o_proj")] = out.detach()
            else:
                self.cur[(l, name)] = out.detach()
        return f

    @staticmethod
    def _cos(a, b):
        a, b = a.float().flatten(1), b.float().flatten(1)
        return torch.nn.functional.cosine_similarity(a, b, dim=1)

    def _stat(self, k, l, mi, out, own_in, in_mod, in_raw, names):
        o_name, own_name, mod_name, raw_name = names
        if k >= 1:
            row = [self._cos(out, self.prev[(l, o_name)]), X._rel_l1(out, self.prev[(l, o_name)]),
                   X._rel_l1(in_mod, self.prev[(l, mod_name)]), X._rel_l1(in_raw, self.prev[(l, raw_name)]),
                   X._rel_l1(own_in, self.prev[(l, own_name)])]
            self.arr[:, k, l, mi, :] = torch.stack(row, 1).cpu().numpy()

    def on_branch(self, k, l, m, u, out, raw):
        if m == "attn":
            q, kk, v = self.cur.pop((l, "q")), self.cur.pop((l, "k")), self.cur.pop((l, "v"))
            qkv = torch.cat([q.flatten(1), kk.flatten(1), v.flatten(1)], 1)
            core, oo = self.cur.pop((l, "core")), self.cur.pop((l, "o_proj"))
            self._stat(k, l, 0, qkv, u, u, raw, ("qkv", "u_attn", "u_attn", "raw_attn"))
            self._stat(k, l, 1, core, qkv, u, raw, ("core", "qkv", "u_attn", "raw_attn"))
            self._stat(k, l, 2, oo, core, u, raw, ("o_proj", "core", "u_attn", "raw_attn"))
            for n, t in (("qkv", qkv), ("core", core), ("o_proj", oo), ("u_attn", u), ("raw_attn", raw)):
                self.prev[(l, n)] = t
        else:
            self._stat(k, l, 3, out, u, u, raw, ("mlp", "u_mlp", "u_mlp", "raw_mlp"))
            for n, t in (("mlp", out), ("u_mlp", u), ("raw_mlp", raw)):
                self.prev[(l, n)] = t


def attach_hooks(policy, rec):
    hs = []
    for l, layer in enumerate(policy.model.paligemma_with_expert.gemma_expert.model.layers):
        a = layer.self_attn
        for name, mod in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("o_proj", a.o_proj)):
            hs.append(mod.register_forward_hook(rec.hook(l, name)))
    return hs


def run_q2q3(q3_n=20):
    split = json.loads((RES / "split.json").read_text())
    UNITS.mkdir(parents=True, exist_ok=True)
    # Q3 subset: first q3_n/2 train calls of each suite
    q3 = [e for e in split["train"] if e["suite"] == "libero_spatial"][: q3_n // 2] + \
         [e for e in split["train"] if e["suite"] == "libero_10"][: q3_n // 2]
    q3_keys = {key(e) for e in q3}
    rest = [e for e in split["train"] + split["test"] if key(e) not in q3_keys]
    units = [("q3", b) for b in batches(q3)] + [("q2", b) for b in batches(rest)]
    todo = [(kind, b) for kind, b in units if not (UNITS / f"{kind}_{key(b[0])}.npz").exists()]
    gpu_gate.status(f"stage2 Q2/Q3: {len(todo)}/{len(units)} units to go (B={B}, Q3 calls={len(q3)})")
    if not todo:
        return
    gpu_gate.wait_idle("stage2 Q2/Q3 (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    cells = [(k, l, m) for k in range(1, STEPS) for l in range(X.N_LAYERS) for m in X.MODULES]
    for n, (kind, entries) in enumerate(todo):
        gpu_gate.wait_idle(f"stage2 {kind} unit {n + 1}/{len(todo)}")
        t0 = time.time()
        with torch.inference_mode():
            batch, noise = load_batch(entries)
            ps = X.prefix_state(policy, batch)
            rec = Recorder(len(entries))
            hs = attach_hooks(policy, rec)
            store = {} if kind == "q3" else None
            X.set_plan(store=store, recorder=rec)
            xf, xs = X.denoise(policy, ps, noise.clone(), keep_x=True)
            for h in hs:
                h.remove()
            X.set_plan(active=True)
            base = X.chunk_from_x(xf)
            out = {"q2": rec.arr, "keys": np.array([key(e) for e in entries])}
            if kind == "q3":
                sens = np.full((len(entries), STEPS, X.N_LAYERS, len(X.MODULES)), np.nan, np.float32)
                for (k, l, m) in cells:
                    X.set_plan(override={(k, l, m): store[(k - 1, l, m)]})
                    xk = X.denoise(policy, ps, xs[k].clone(), start_step=k)
                    sens[:, k, l, X.MODULES.index(m)] = X.mse(X.chunk_from_x(xk), base).cpu().numpy()
                out["sens"] = sens
                del store
            X.set_plan(active=False)
        np.savez_compressed(UNITS / f"{kind}_{key(entries[0])}.npz", **out)
        gpu_gate.status(f"stage2 {kind} unit {n + 1}/{len(todo)} done ({len(entries)} calls, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    gpu_gate.status("stage2 Q2/Q3: DONE")


# ------------------------------------------------------------------------------------------------------- Q4 policies
def guard_ok(steps: set, k: int, max_consec=2, last=STEPS - 1) -> bool:
    if not (1 <= k < last):
        return False
    s = steps | {k}
    run = 0
    for i in range(STEPS):
        run = run + 1 if i in s else 0
        if run > max_consec:
            return False
    return True


def even_steps(r: int) -> list[int]:
    """r reused steps spread over 1..8 under the guard (U / A knob)."""
    table = {1: [5], 2: [3, 6], 3: [2, 5, 8], 4: [1, 3, 5, 7], 5: [1, 2, 4, 6, 7], 6: [1, 2, 4, 5, 7, 8]}
    return table[r]


def _dp_cell(costs, max_consec=2):
    """costs[k] for k = 1..8 (include k -> add costs[k]); choose a subset with no run longer than max_consec that
    minimizes the sum. Exact DP over (step, current run length)."""
    best = {0: (0.0, [])}
    for k in range(1, STEPS - 1):
        nxt = {}
        for run, (c, sel) in best.items():
            for r2, c2, s2 in ((0, c, sel), (run + 1, c + costs[k], sel + [k])):
                if r2 > max_consec:
                    continue
                if r2 not in nxt or c2 < nxt[r2][0]:
                    nxt[r2] = (c2, s2)
        best = nxt
    return min(best.values(), key=lambda t: t[0])[1]


def map_greedy(score: np.ndarray, target: float, max_consec=2) -> list:
    """Fixed reuse map from a per-cell score[k, l, m] (lower = cheaper to reuse), FLOPs-weighted.
    For a multiplier lam, every (layer, module) independently picks the guard-feasible step set minimizing
    sum_k (score - lam * MAC_m / MAC_ref); lam is bisected so that the saved fraction is the smallest one >= target
    (capped at the guard maximum 59.6 %). Name kept for history: this replaced a plain greedy that packed poorly."""
    ref = X.FLOPS["per_layer"]["mlp"]
    scale = np.nanmedian(score[1:STEPS - 1]) + 1e-30

    def build(lam):
        plan = []
        for l in range(X.N_LAYERS):
            for mi, m in enumerate(X.MODULES):
                costs = {k: float(score[k, l, mi]) / scale - lam * X.FLOPS["per_layer"][m] / ref for k in range(1, STEPS - 1)}
                plan += [(k, l, m) for k in _dp_cell(costs, max_consec)]
        return plan

    lo, hi = 0.0, 1.0
    while X.saved_fraction(build(hi)) < min(target, 0.596) - 1e-9 and hi < 1e12:
        hi *= 4
    for _ in range(60):
        mid = (lo + hi) / 2
        if X.saved_fraction(build(mid)) >= min(target, 0.596) - 1e-9:
            hi = mid
        else:
            lo = mid
    return build(hi)


def gpu_note(prefix):
    """Which GPU computed the unit files `prefix`_*.json / .npz (files without a 'gpu' field: GPU1, the only GPU before
    2026-12-04 21:40). Every comparison is inside one unit, i.e. on one GPU."""
    cnt = {}
    for f in UNITS.glob(f"{prefix}_*"):
        if f.suffix == ".json":
            g = json.loads(f.read_text()).get("gpu", 1)
        elif f.suffix == ".npz":
            d = np.load(f)
            g = int(np.ravel(d["gpu"])[0]) if "gpu" in d.files else 1
        else:
            continue
        cnt[g] = cnt.get(g, 0) + 1
    name = {1: "GPU1 RTX PRO 5000", 0: "GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap)"}
    return " + ".join(f"{name.get(g, g)} {n} units" for g, n in sorted(cnt.items(), reverse=True)) + "; comparisons within a unit (same GPU)"


def load_units(kind):
    arrs = {}
    for f in sorted(UNITS.glob(f"{kind}_*.npz")):
        d = np.load(f)
        for name in d.files:
            arrs.setdefault(name, []).append(d[name])
    return {k: np.concatenate(v) for k, v in arrs.items()}


def build_configs():
    q3 = load_units("q3")
    sens = np.nanmean(q3["sens"], 0)                                    # [k, l, m]
    q2 = np.concatenate([load_units("q3")["q2"], load_units("q2")["q2"]]) if list(UNITS.glob("q2_*.npz")) else q3["q2"]
    q2_train = q3["q2"]
    # similarity-ranked map (extra, EVO check): mean modulated-input change of the branch, train calls of Q3
    cmod = np.stack([np.nanmean(q2_train[:, :, :, 2, 2], 0), np.nanmean(q2_train[:, :, :, 3, 2], 0)], -1)  # attn (o_proj row), mlp
    cfgs = []
    for n in (9, 8, 7, 6, 5, 4):
        cfgs.append({"name": f"S{n}", "family": "S", "steps": n})
    for r in range(1, 7):
        st = even_steps(r)
        cfgs.append({"name": f"U_r{r}", "family": "U", "plan": [(k, l, m) for k in st for l in range(X.N_LAYERS) for m in X.MODULES]})
        cfgs.append({"name": f"A_r{r}", "family": "A", "plan": [(k, l, "attn") for k in st for l in range(X.N_LAYERS)]})
    for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        cfgs.append({"name": f"M_{int(t * 100)}", "family": "M", "plan": map_greedy(sens, t)})
        cfgs.append({"name": f"Msim_{int(t * 100)}", "family": "Msim", "plan": map_greedy(cmod, t)})
    for c in cfgs:
        if "plan" in c:
            c["saved_nominal"] = X.saved_fraction(c["plan"])
        else:
            c["saved_nominal"] = 1 - c["steps"] / STEPS
    return cfgs, sens, q2


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    r = spearmanr(a[ok], b[ok])
    return float(r.correlation), int(ok.sum())


def g1_value():
    q2 = np.concatenate([load_units("q3")["q2"]] + ([load_units("q2")["q2"]] if list(UNITS.glob("q2_*.npz")) else []))
    # branch-level: attn = o_proj row (index 2), mlp (index 3); c = rel_in_mod (2), b = rel_out (1)
    c = np.concatenate([q2[:, 1:, :, 2, 2].ravel(), q2[:, 1:, :, 3, 2].ravel()])
    b = np.concatenate([q2[:, 1:, :, 2, 1].ravel(), q2[:, 1:, :, 3, 1].ravel()])
    return spearman(c, b)


def eval_configs(entries, cfgs, tag, deltas=None, stage="stage2"):
    """Run every config on `entries` (batched); returns per-call MSE and saved fraction per config."""
    UNITS.mkdir(parents=True, exist_ok=True)
    allb = batches(entries)
    if all((UNITS / f"{tag}_{key(b[0])}.json").exists() for b in allb):
        gpu_gate.status(f"{stage} {tag}: all {len(allb)} units present")
        return
    gpu_gate.wait_idle(f"{stage} {tag} (load)")
    X.set_determinism()
    policy, *_ = X.build_policy()
    for n, ents in enumerate(allb):
        f = UNITS / f"{tag}_{key(ents[0])}.json"
        if gpu_gate.taken(f):
            continue
        gpu_gate.wait_idle(f"{stage} {tag} unit {n + 1}/{len(allb)}")
        if not gpu_gate.claim(f):  # two workers (GPU0 + GPU1) share the unit list
            continue
        t0 = time.time()
        res = {"keys": [key(e) for e in ents], "suite": [e["suite"] for e in ents], "mse": {}, "saved": {}, "gpu": gpu_gate.GPU}
        with torch.inference_mode():
            batch, noise = load_batch(ents)
            ps = X.prefix_state(policy, batch)
            X.set_plan(active=True)
            base = X.chunk_from_x(X.denoise(policy, ps, noise.clone()))
            for c in cfgs:
                if c["family"] == "S":
                    X.set_plan(active=True)
                    out = X.denoise(policy, ps, noise.clone(), num_steps=c["steps"])
                    saved = [1 - c["steps"] / STEPS] * len(ents)
                else:
                    X.set_plan(plan=c["plan"])
                    out = X.denoise(policy, ps, noise.clone())
                    saved = [X.saved_fraction(c["plan"])] * len(ents)
                res["mse"][c["name"]] = X.mse(X.chunk_from_x(out), base).cpu().tolist()
                res["saved"][c["name"]] = saved
            for d in deltas or []:
                name = f"D_{d:.4g}"
                X.set_plan(delta={"attn": d, "mlp": d})
                out = X.denoise(policy, ps, noise.clone())
                tot = X.FLOPS["per_step"] * STEPS
                sv = torch.zeros(len(ents), device="cuda")
                for (l, m), cnt in X.CTX.reuse_count.items():
                    sv += cnt.float() * X.FLOPS["per_layer"][m]
                res["mse"][name] = X.mse(X.chunk_from_x(out), base).cpu().tolist()
                res["saved"][name] = (sv / tot).cpu().tolist()
            X.set_plan(active=False)
        f.write_text(json.dumps(res))
        gpu_gate.release(f)
        gpu_gate.status(f"{stage} {tag} unit {n + 1}/{len(allb)} done ({len(ents)} calls, {len(cfgs)} cfgs, "
                        f"{len(deltas or [])} deltas, {time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    gpu_gate.status(f"{stage} {tag}: worker DONE")


def run_q4():
    split = json.loads((RES / "split.json").read_text())
    cfgs, sens, _ = build_configs()
    (RES / "q4_configs.json").write_text(json.dumps(cfgs))
    g1, n = g1_value()
    deltas = None
    if g1 >= 0.6:
        deltas = [float(x) for x in np.geomspace(0.005, 0.5, 16)]
        eval_configs(split["train"], [], "q4train_delta", deltas)  # delta calibration on train
    gpu_gate.status(f"stage2 Q4: G1 Spearman(c,b) = {g1:.3f} (n={n}) -> {'online delta (D) included' if deltas else 'fixed maps only'}")
    eval_configs(split["test"], cfgs, "q4test", deltas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "q2q3", "q4"])
    ap.add_argument("--q3-n", type=int, default=20)
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    if a.cmd == "split":
        s = make_split()
        print({k: (len(v) if isinstance(v, list) else v) for k, v in s.items()})
    elif a.cmd == "q2q3":
        run_q2q3(a.q3_n)
    else:
        run_q4()
