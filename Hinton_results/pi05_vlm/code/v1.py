"""exp4 stage V1/V2: VLM cross-call reuse — exactness, MAC table, consecutive-call similarity, single-cell sensitivity.

    python v1.py exact     # bit-exact checks of the hook (no reuse == original; last-layer dead compute)
    python v1.py mac       # MAC table per policy call  -> results/mac.json
    python v1.py sim       # consecutive-call similarity of branch outputs / K/V per (layer, module, token group)
                           #   + whole-VLM reuse and chunk-extension (n_action_steps 20) baselines -> results/sim.npz
    python v1.py sens      # single-cell sensitivity: reuse (l, m) from call c-1 / c-2           -> results/sens.npz

Data: exp2 saved observations (obs/, consecutive calls every 10 env steps, fixed noise per call), calls of
exp2 results/split.json with call >= 2 (c-1 and c-2 exist). Error = MSE of the action chunk (normalized, 7 dims) vs
full compute of the same call with the same noise in the same batch composition; "exec" = first 10 actions only
(what the robot executes with n_action_steps 10). Only statistics are stored (no activation tensors).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import numpy as np
import torch

import v4core as V4

X = V4.X
RES = V4.E / "results"
RES.mkdir(exist_ok=True)
B = 8
MODS = ("attn", "mlp", "k", "v")
GROUPS = ("img0", "img1", "img2", "lang")


def gpu_free_mb():
    gi = os.environ.get("EXP4_GPU", "1")
    out = subprocess.run(["nvidia-smi", "-i", gi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip())


def entries(split="train", min_call=2):
    sp = json.loads((X.HERE / "results" / "split.json").read_text())
    idx = X.load_obs_index()
    by = {(e["file"], e["call"]): e for e in idx}
    out = []
    for e in sp[split]:
        if e["call"] >= min_call:
            out.append((e, by[(e["file"], e["call"] - 1)], by[(e["file"], e["call"] - 2)]))
    return out


def batches(trip, b=B):
    out = []
    for suite in ("libero_spatial", "libero_10"):
        es = [t for t in trip if t[0]["suite"] == suite]
        out += [es[i:i + b] for i in range(0, len(es), b)]
    return out


def load(es):
    ins, noises = [], []
    for e in es:
        inp, noise, _ = X.load_call(e)
        ins.append(X.unpack_batch(inp))
        noises.append(noise)
    return X.collate(ins), torch.cat(noises).cuda()


def mse(a, b, n=None):
    if n is not None:
        a, b = a[:, :n], b[:, :n]
    return ((a.float() - b.float()) ** 2).flatten(1).mean(1)


def rel(a, b, mask):
    """per-sample ||a-b||_1 / ||a||_1 over tokens where mask [B,T]; a,b [B,T,D] or [B,1,T,d]."""
    if a.dim() == 4:
        a, b = a[:, 0], b[:, 0]
    m = mask.unsqueeze(-1).float()
    num = ((a.float() - b.float()).abs() * m).flatten(1).sum(1)
    den = (a.float().abs() * m).flatten(1).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def gmasks(info):
    g = V4.groups(info)
    pad = info["pad"]
    out = {}
    for name in GROUPS:
        out[name] = pad & g[name].unsqueeze(0) if name in g else torch.zeros_like(pad)
    return out


def load_policy():
    free = gpu_free_mb()
    V4.status(f"load policy (GPU{os.environ.get('EXP4_GPU', '1')} free {free} MB)")
    assert free >= 10000, f"GPU memory gate: free {free} MB < 10 GB"
    X.set_determinism()
    policy, *_ = X.build_policy()
    V4.install(policy)
    return policy


# --------------------------------------------------------------------------------------------------------- exact
def cmd_exact(policy):
    trip = entries("train")[:4]
    batch, noise = load([t[0] for t in trip])
    bprev, _ = load([t[1] for t in trip])
    res = {}
    with torch.inference_mode():
        V4.set_reuse(active=False)
        X.set_plan(active=False)
        ref = X.chunk_from_x(policy.model.sample_actions(*X._inputs(policy, batch), noise=noise.clone(), num_steps=10))
        ps, _, info = V4.prefix(policy, batch)
        hooked = V4.act(policy, ps, noise)
        res["hooked_vs_original_maxabs"] = float((hooked - ref).abs().max())
        ps, rec, _ = V4.prefix(policy, batch, record=True)
        res["record_vs_original_maxabs"] = float((V4.act(policy, ps, noise) - ref).abs().max())
        _, src, _ = V4.prefix(policy, bprev, record=True)
        L = V4.N_VLM - 1
        ps, _, inf2 = V4.prefix(policy, batch, reuse=[(L, "attn"), (L, "mlp")], kv="fresh", src=src)
        res["last_layer_dead_fresh_kv_maxabs"] = float((V4.act(policy, ps, noise) - ref).abs().max())
        res["last_layer_count"] = {f"{k}": v for k, v in inf2["count"].items()}
        ps, _, _ = V4.prefix(policy, batch, reuse=[(L, "attn")], kv="stale", src=src)
        res["last_layer_attn_stale_kv_mse"] = mse(V4.act(policy, ps, noise), ref).tolist()
        # token-group path with an all-True token mask must equal the whole-cell path
        tok_all = torch.ones(info["pad"].shape[1], dtype=torch.bool, device="cuda")
        for kv in ("stale", "fresh"):
            ps, _, _ = V4.prefix(policy, batch, reuse=[(3, "attn"), (3, "mlp")], kv=kv, src=src)
            a1 = V4.act(policy, ps, noise)
            ps, _, _ = V4.prefix(policy, batch, reuse=[(3, "attn"), (3, "mlp")], kv=kv, src=src, tok=tok_all)
            a2 = V4.act(policy, ps, noise)
            res[f"tok_all_vs_cell_{kv}_maxabs"] = float((a1 - a2).abs().max())
            res[f"layer3_reuse_{kv}_mse"] = mse(a1, ref).tolist()
        res["n_img"] = info["n_img"]
        res["img_masks"] = info["img_masks"].int().tolist()
        res["T"] = int(info["pad"].shape[1])
        res["valid_tokens"] = info["pad"].sum(1).tolist()
        res["dtype"] = str(policy.model.paligemma_with_expert.paligemma.language_model.layers[0].mlp.gate_proj.weight.dtype)
    (RES / "exact.json").write_text(json.dumps(res, indent=1))
    V4.status(f"V1 exact: {json.dumps(res)}")
    assert res["hooked_vs_original_maxabs"] == 0.0 and res["record_vs_original_maxabs"] == 0.0
    assert res["last_layer_dead_fresh_kv_maxabs"] == 0.0


# ----------------------------------------------------------------------------------------------------------- mac
def cmd_mac(policy):
    mt = V4.mac_table(policy)
    (RES / "mac.json").write_text(json.dumps(mt, indent=1))
    lay = mt["vlm_layer"]
    V4.status(f"V1 mac: VLM {mt['vlm'] / 1e9:.0f} GMAC, SigLIP {mt['siglip'] / 1e9:.0f}, expert {mt['expert'] / 1e9:.0f}, "
              f"total {mt['total'] / 1e9:.0f}; per VLM layer attn {lay['attn'] / 1e9:.2f} (kv {lay['kv'] / 1e9:.2f}) "
              f"mlp {lay['mlp'] / 1e9:.2f} GMAC")


# ----------------------------------------------------------------------------------------------------------- sim
def cmd_sim(policy):
    trip = entries("train")
    bl = batches(trip)
    N = len(trip)
    S = np.full((N, V4.N_VLM, len(MODS), len(GROUPS), 2), np.nan, np.float32)   # rel L1 target vs c-1 / c-2
    EMB = np.full((N, len(GROUPS), 2), np.nan, np.float32)
    KEYS, SUITE = [], []
    base_err = {k: [] for k in ("vlm_all_stale_c1", "vlm_all_fresh_c1", "vlm_all_stale_c2", "chunk_ext_c1", "chunk_ext_c2")}
    base_exec = {k: [] for k in base_err}
    i0 = 0
    t0 = time.time()
    with torch.inference_mode():
        for bi, ts in enumerate(bl):
            batch, noise = load([t[0] for t in ts])
            b1, n1 = load([t[1] for t in ts])
            b2, n2 = load([t[2] for t in ts])
            ps, rec, info = V4.prefix(policy, batch, record=True)
            base = V4.act(policy, ps, noise)
            ps1, r1, _ = V4.prefix(policy, b1, record=True)
            a1 = V4.act(policy, ps1, n1)
            ps2, r2, _ = V4.prefix(policy, b2, record=True)
            a2 = V4.act(policy, ps2, n2)
            gm = gmasks(info)
            n = len(ts)
            for l in range(V4.N_VLM):
                for mi, m in enumerate(MODS):
                    for gi, g in enumerate(GROUPS):
                        if gm[g].any():
                            S[i0:i0 + n, l, mi, gi, 0] = rel(rec[(l, m)], r1[(l, m)], gm[g]).cpu().numpy()
                            S[i0:i0 + n, l, mi, gi, 1] = rel(rec[(l, m)], r2[(l, m)], gm[g]).cpu().numpy()
            for gi, g in enumerate(GROUPS):
                if gm[g].any():
                    EMB[i0:i0 + n, gi, 0] = rel(rec["emb"], r1["emb"], gm[g]).cpu().numpy()
                    EMB[i0:i0 + n, gi, 1] = rel(rec["emb"], r2["emb"], gm[g]).cpu().numpy()
            allc = [(l, m) for l in range(V4.N_VLM) for m in ("attn", "mlp")]
            for name, src, kv in (("vlm_all_stale_c1", r1, "stale"), ("vlm_all_fresh_c1", r1, "fresh"), ("vlm_all_stale_c2", r2, "stale")):
                p, _, _ = V4.prefix(policy, batch, reuse=allc, kv=kv, src=src)
                out = V4.act(policy, p, noise)
                base_err[name] += mse(out, base).tolist()
                base_exec[name] += mse(out, base, 10).tolist()
            # chunk extension: the robot keeps executing the earlier call's chunk (n_action_steps 20 / 30)
            for name, prev, off in (("chunk_ext_c1", a1, 10), ("chunk_ext_c2", a2, 20)):
                ext = prev[:, off:off + 10]
                base_exec[name] += mse(ext, base, 10).tolist()
                base_err[name] += [float("nan")] * n
            KEYS += [f"{t[0]['file'][:-3]}_c{t[0]['call']}" for t in ts]
            SUITE += [t[0]["suite"] for t in ts]
            i0 += n
            del rec, r1, r2
            torch.cuda.empty_cache()
            V4.status(f"V1 sim batch {bi + 1}/{len(bl)} ({i0}/{N} calls, {time.time() - t0:.0f}s)")
    np.savez_compressed(RES / "sim.npz", S=S, EMB=EMB, keys=np.array(KEYS), suite=np.array(SUITE), mods=np.array(MODS),
                        groups=np.array(GROUPS), **{f"err_{k}": np.array(v) for k, v in base_err.items()},
                        **{f"exec_{k}": np.array(v) for k, v in base_exec.items()})
    V4.status("V1 sim DONE: " + ", ".join(f"{k} exec median {np.nanmedian(v):.2e}" for k, v in base_exec.items()))


# ---------------------------------------------------------------------------------------------------------- sens
def cmd_sens(policy, limit=None):
    trip = entries("train")
    if limit:
        trip = trip[:limit]
    bl = batches(trip)
    N = len(trip)
    CELLS = [(l, m, kv) for l in range(V4.N_VLM) for (m, kv) in (("attn", "stale"), ("attn", "fresh"), ("mlp", "-"))]
    ERR = np.full((N, len(CELLS), 2), np.nan, np.float32)
    EXE = np.full((N, len(CELLS), 2), np.nan, np.float32)
    i0 = 0
    t0 = time.time()
    with torch.inference_mode():
        for bi, ts in enumerate(bl):
            batch, noise = load([t[0] for t in ts])
            b1, _ = load([t[1] for t in ts])
            b2, _ = load([t[2] for t in ts])
            ps, _, _ = V4.prefix(policy, batch)
            base = V4.act(policy, ps, noise)
            n = len(ts)
            for si, bsrc in enumerate((b1, b2)):
                _, src, _ = V4.prefix(policy, bsrc, record=True)
                for ci, (l, m, kv) in enumerate(CELLS):
                    p, _, _ = V4.prefix(policy, batch, reuse=[(l, m)], kv=kv if m == "attn" else "stale", src=src)
                    out = V4.act(policy, p, noise)
                    ERR[i0:i0 + n, ci, si] = mse(out, base).cpu().numpy()
                    EXE[i0:i0 + n, ci, si] = mse(out, base, 10).cpu().numpy()
                del src
                torch.cuda.empty_cache()
            i0 += n
            V4.status(f"V2 sens batch {bi + 1}/{len(bl)} ({i0}/{N} calls, {time.time() - t0:.0f}s)")
    np.savez_compressed(RES / ("sens.npz" if not limit else "sens_smoke.npz"), ERR=ERR, EXE=EXE,
                        cells=np.array([f"{l}:{m}:{kv}" for l, m, kv in CELLS]))
    med = np.nanmedian(ERR[:, :, 0], 0)
    top = np.argsort(med)[:6]
    V4.status("V2 sens DONE: lowest median (c-1): " + ", ".join(f"{CELLS[i]} {med[i]:.1e}" for i in top))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="+", choices=["exact", "mac", "sim", "sens", "sens_smoke"])
    a = ap.parse_args()
    pol = load_policy()
    for c in a.cmd:
        if c == "sens_smoke":
            cmd_sens(pol, limit=B)
        else:
            {"exact": cmd_exact, "mac": cmd_mac, "sim": cmd_sim, "sens": cmd_sens}[c](pol)
