"""exp4 V2b: token-level cross-call reuse of the VLM for image tokens that changed little since the previous call.

Rule (decided before seeing results): per call, score each valid image token (main + wrist camera slots) by the relative
L1 change of its SigLIP embedding vs the previous call (c-1); reuse the lowest-scoring fraction q of them in ALL 18 VLM
layers (their attention output, MLP output and K/V come from c-1; the other tokens are computed and attend to the reused
K/V). Control: the same number of tokens chosen at random. Language/state tokens are always computed (their positions
shift between calls when the state tokenizes to a different length).

Saving (computed): reused tokens skip q/k/v/o projections, their attention-core rows and the MLP in every layer.
Reported vs the pad-free VLM (valid tokens only) and vs the whole call.

    python v2tok.py   -> results/tok.npz, STATUS line
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

import v1
import v4core as V4

QS = (0.1, 0.25, 0.5, 0.75, 0.9)
MODES = ("lowchange", "random", "lowchange_main_only")


def tok_scores(rec, r1, info):
    """per-token rel L1 of the prefix embedding (c vs c-1) [B, T]; +inf outside valid image tokens of the 2 real cameras."""
    e, p = rec["emb"].float(), r1["emb"].float()
    s = (e - p).abs().sum(-1) / e.abs().sum(-1).clamp_min(1e-12)
    g = V4.groups(info)
    img = (g["img0"] | g["img1"]).unsqueeze(0) & info["pad"]
    return torch.where(img, s, torch.full_like(s, float("inf"))), g


def select(score, q, mode, g, gen):
    B, T = score.shape
    out = torch.zeros(B, T, dtype=torch.bool, device=score.device)
    for b in range(B):
        sc = score[b].clone()
        if mode == "lowchange_main_only":
            sc[~g["img0"]] = float("inf")
        valid = torch.isfinite(sc)
        nv = int(valid.sum())
        k = int(round(q * (int((torch.isfinite(score[b])).sum()))))  # fraction of all valid image tokens
        k = min(k, nv)
        if mode == "random":
            idx = torch.nonzero(valid).flatten()
            idx = idx[torch.randperm(len(idx), generator=gen, device="cpu").to(idx.device)[:k]]
        else:
            idx = torch.argsort(sc)[:k]
        out[b, idx] = True
    return out


def saved_mac(mt, n_reused, T_valid):
    d = mt["dims"]
    D, F, H, KV, hd, L = d["D"], d["F"], d["H"], d["KV"], d["hd"], d["L"]
    per_tok = D * H * hd + 2 * D * KV * hd + H * hd * D + 3 * D * F
    core_rows = 2 * H * T_valid * hd
    return L * n_reused * (per_tok + core_rows)


def main():
    policy = v1.load_policy()
    trip = v1.entries("train")
    bl = v1.batches(trip)
    N = len(trip)
    ERR = np.full((N, len(MODES), len(QS)), np.nan, np.float32)
    EXE = np.full_like(ERR, np.nan)
    SAV = np.full_like(ERR, np.nan)   # fraction of pad-free VLM MAC
    SAVT = np.full_like(ERR, np.nan)  # fraction of whole pad-free call MAC
    gen = torch.Generator().manual_seed(0)
    i0 = 0
    t0 = time.time()
    with torch.inference_mode():
        for bi, ts in enumerate(bl):
            batch, noise = v1.load([t[0] for t in ts])
            b1, _ = v1.load([t[1] for t in ts])
            ps, rec, info = V4.prefix(policy, batch, record=True)
            base = V4.act(policy, ps, noise)
            _, r1, _ = V4.prefix(policy, b1, record=True)
            score, g = tok_scores(rec, r1, info)
            n = len(ts)
            Tv = info["pad"].sum(1).float()
            allc = [(l, m) for l in range(V4.N_VLM) for m in ("attn", "mlp")]
            for mi, mode in enumerate(MODES):
                for qi, q in enumerate(QS):
                    tok = select(score, q, mode, g, gen)
                    p, _, _ = V4.prefix(policy, batch, reuse=allc, kv="stale", src=r1, tok=tok)
                    out = V4.act(policy, p, noise)
                    ERR[i0:i0 + n, mi, qi] = v1.mse(out, base).cpu().numpy()
                    EXE[i0:i0 + n, mi, qi] = v1.mse(out, base, 10).cpu().numpy()
                    for b in range(n):
                        T = int(Tv[b])
                        mt = V4.mac_table(policy, T=T, n_img=2)
                        lay = mt["vlm_layer"]
                        vlm_free = mt["vlm"] - (lay["attn"] - lay["kv"] + lay["mlp"])  # pad-free, dead last layer removed
                        sv = saved_mac(mt, int(tok[b].sum()), T)
                        SAV[i0 + b, mi, qi] = sv / mt["vlm"]
                        SAVT[i0 + b, mi, qi] = sv / mt["total"]
            i0 += n
            del rec, r1
            torch.cuda.empty_cache()
            V4.status(f"V2b tok batch {bi + 1}/{len(bl)} ({i0}/{N} calls, {time.time() - t0:.0f}s)")
    np.savez_compressed(V4.E / "results" / "tok.npz", ERR=ERR, EXE=EXE, SAV=SAV, SAVT=SAVT, qs=np.array(QS), modes=np.array(MODES))
    msg = []
    for mi, mode in enumerate(MODES):
        msg.append(mode + ": " + ", ".join(f"q{q} sav{np.nanmean(SAV[:, mi, qi]) * 100:.0f}% med {np.nanmedian(ERR[:, mi, qi]):.1e}"
                                           for qi, q in enumerate(QS)))
    V4.status("V2b tok DONE: " + " | ".join(msg))


if __name__ == "__main__":
    main()
