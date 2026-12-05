"""exp4 V1b: exact ("free") VLM savings that need no reuse, checked on saved calls (batch 1).

  1. padding tokens: pi0.5 LIBERO fills 3 camera slots (the 3rd is an empty, masked camera) and pads the language/state
     tokens to 200. Masked tokens are never attended to (prefix and expert both use the pad mask) and positions come
     from cumsum(pad mask), so dropping them is mathematically exact. Checked by running the prefix on valid tokens only.
  2. last VLM layer: only its k/v projections feed the expert (pi0.5 discards prefix hidden states) — checked bit-exact
     in v1.py exact.
Numerical floor for comparison: the same call computed at batch 1 vs inside a batch of 8 (bf16 GEMM shapes differ).

    python v1b.py [--n 40]   -> results/pad_check.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import v1
import v4core as V4

X = V4.X
m5 = V4.m5


@torch.no_grad()
def prefix_valid(policy, batch):
    """Prefix on valid tokens only (batch 1): drop masked camera slots and language padding."""
    model = policy.model
    images, img_masks = policy._preprocess_images(batch)
    keep = [i for i, m in enumerate(img_masks) if bool(m.all())]
    tokens, masks = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    nl = int(masks.sum())
    assert bool(masks[:, :nl].all()), "language padding is not at the end"
    emb, pad, att = model.embed_prefix([images[i] for i in keep], [img_masks[i] for i in keep], tokens[:, :nl], masks[:, :nl])
    att2 = m5.make_att_2d_masks(pad, att)
    pos = torch.cumsum(pad, dim=1) - 1
    att4 = model._prepare_attention_masks_4d(att2)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(attention_mask=att4, position_ids=pos, past_key_values=None,
                                                 inputs_embeds=[emb, None], use_cache=True)
    return (pad, pkv), {"n_img_kept": len(keep), "n_lang": nl, "T": int(pad.shape[1])}


def main(n):
    policy = v1.load_policy()
    trip = v1.entries("train")
    sel = [t for t in trip if t[0]["suite"] == "libero_spatial"][: n // 2] + [t for t in trip if t[0]["suite"] == "libero_10"][: n // 2]
    res = {"pad_mse": [], "batch_floor_mse": [], "pad_maxabs": [], "T_valid": [], "n_img_kept": [], "n_lang": []}
    with torch.inference_mode():
        for i in range(0, len(sel), v1.B):
            es = [t[0] for t in sel[i:i + v1.B]]
            batch8, noise8 = v1.load(es)
            ps, _, _ = V4.prefix(policy, batch8)
            full8 = V4.act(policy, ps, noise8)
            for j, e in enumerate(es):
                b1, n1 = v1.load([e])
                ps, _, _ = V4.prefix(policy, b1)
                full1 = V4.act(policy, ps, n1)
                psv, info = prefix_valid(policy, b1)
                val1 = V4.act(policy, psv, n1)
                res["pad_mse"].append(float(v1.mse(val1, full1)[0]))
                res["pad_maxabs"].append(float((val1 - full1).abs().max()))
                res["batch_floor_mse"].append(float(v1.mse(full1, full8[j:j + 1])[0]))
                res["T_valid"].append(info["T"])
                res["n_img_kept"].append(info["n_img_kept"])
                res["n_lang"].append(info["n_lang"])
    mt_full = V4.mac_table(policy)
    Tv = int(round(np.mean(res["T_valid"])))
    mt_valid = V4.mac_table(policy, T=Tv, n_img=2)
    lay = mt_valid["vlm_layer"]
    dead_last = lay["attn"] - lay["kv"] + lay["mlp"]
    res["summary"] = {
        "n_calls": len(res["pad_mse"]),
        "pad_mse_median": float(np.median(res["pad_mse"])), "pad_mse_max": float(np.max(res["pad_mse"])),
        "batch_floor_mse_median": float(np.median(res["batch_floor_mse"])), "batch_floor_mse_max": float(np.max(res["batch_floor_mse"])),
        "T_valid_mean": float(np.mean(res["T_valid"])), "n_lang_mean": float(np.mean(res["n_lang"])),
        "mac_full_GMAC": {k: mt_full[k] / 1e9 for k in ("vlm", "siglip", "expert", "total")},
        "mac_valid_GMAC": {k: mt_valid[k] / 1e9 for k in ("vlm", "siglip", "expert", "total")},
        "mac_valid_minus_dead_last_layer_vlm_GMAC": (mt_valid["vlm"] - dead_last) / 1e9,
        "note": "expert MAC is the exp2 model (prefix 968 in its attention core); its change with fewer prefix tokens is ignored (<1 % of total)",
    }
    (V4.E / "results" / "pad_check.json").write_text(json.dumps(res, indent=1))
    V4.status("V1b pad check: " + json.dumps(res["summary"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    main(ap.parse_args().n)
