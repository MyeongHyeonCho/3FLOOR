"""exp4 core: cross-CALL reuse of PaliGemma (VLM, Gemma-2B prefix) layer branches in pi0.5 (user request 2026-12-05 ~22:30:
"GR00T 끝나면 VLM 확장도 진행하자"). Training-free, offline on exp2's saved consecutive calls.

The prefix (3 camera slots x 256 SigLIP tokens + 200 language/state tokens = 968) runs ONCE per policy call, so there is no
denoising-step axis inside it. The reuse axis is across consecutive calls of an episode (one call every n_action_steps=10
env steps). A cell is (VLM layer l, module m):
  attn = attention branch output (o_proj output, before the residual) of layer l, taken from an earlier call.
         The layer's K/V (what the action expert attends to) is either the earlier call's K/V too (kv="stale": the whole
         attention block is skipped) or recomputed from the current layer input (kv="fresh": only k/v proj + RoPE run).
  mlp  = MLP output of layer l from an earlier call.
Norms, residual adds, SigLIP, embeddings and the whole action expert are always computed.

Hook: a second class-level patch of GemmaDecoderLayer.forward on top of exp2's x2core patch; it acts only on layers
flagged `_x4_vlm` (the 18 PaliGemma language-model layers) while V.active. With no reuse it performs the same ops in the
same order as the original layer (checked bit-exact by v1.py exact).
Only the prefix KV cache leaves the prefix forward (pi0.5 discards the prefix hidden states), so in the LAST VLM layer only
k/v proj are live: its q/attention-core/o_proj and MLP are dead compute (v1.py exact checks this too).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

E = Path(__file__).resolve().parent
X2 = E.parent / "exp2_module_reuse"
sys.path.insert(0, str(X2))

import x2core as X  # noqa: E402
from transformers.models.gemma import modeling_gemma as mg  # noqa: E402

from lerobot.policies.pi05 import modeling_pi05 as m5  # noqa: E402

N_VLM = 18
STATUS = E / "STATUS"


@dataclass
class VCtx:
    active: bool = False
    reuse: frozenset = frozenset()      # {(l, m)} reused in this prefix forward
    kv: str = "stale"                   # attn cells: "stale" (earlier call's K/V) | "fresh" (recompute k/v proj)
    src: dict | None = None             # (l, "attn"|"mlp"|"k"|"v") -> tensor from the source call (same batch order)
    tok: torch.Tensor | None = None     # optional bool [T] or [B, T] token mask: reuse only these tokens (others computed)
    record: dict | None = None          # if a dict: filled with this forward's (l, m) outputs and (l, "k"/"v")
    count: dict = field(default_factory=dict)


V = VCtx()
_ORIG = {}


def status(msg):
    import datetime as dt
    line = f"[{dt.datetime.now():%m-%d %H:%M:%S}] {msg}"
    with open(STATUS, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def _tokmask(ndim_kv=False):
    """V.tok as a broadcastable mask: [T] (all samples) or [B, T] (per sample)."""
    t = V.tok if V.tok.dim() == 2 else V.tok.unsqueeze(0)
    return t[:, None, :, None] if ndim_kv else t[:, :, None]


def _mix(old, fresh):
    if V.tok is None:
        return old
    return torch.where(_tokmask(), old, fresh)


def _attn_tok(sa, u, attention_mask, cache, cache_position, position_embeddings, l):
    """GemmaAttention.forward (eager) where the reused tokens (V.tok) take the source call's K/V (stale) or fresh K/V
    (V.kv == "fresh"), and their attention output is the source call's; the other tokens are computed normally."""
    shp = (*u.shape[:-1], -1, sa.head_dim)
    q = sa.q_proj(u).view(shp).transpose(1, 2)
    k = sa.k_proj(u).view(shp).transpose(1, 2)
    v = sa.v_proj(u).view(shp).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = mg.apply_rotary_pos_emb(q, k, cos, sin)
    if V.kv == "stale":
        km = _tokmask(ndim_kv=True)
        k = torch.where(km, V.src[(l, "k")], k)
        v = torch.where(km, V.src[(l, "v")], v)
    k, v = cache.update(k, v, l, {"sin": sin, "cos": cos, "cache_position": cache_position})
    o, _ = mg.eager_attention_forward(sa, q, k, v, attention_mask, dropout=0.0, scaling=sa.scaling)
    o = sa.o_proj(o.reshape(*u.shape[:-1], -1).contiguous())
    return _mix(V.src[(l, "attn")], o)


def _vlm_forward(prev):
    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False,
                use_cache=False, cache_position=None, position_embeddings=None, adarms_cond=None, **kwargs):
        if not (V.active and getattr(self, "_x4_vlm", False)):
            return prev(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache,
                        cache_position=cache_position, position_embeddings=position_embeddings, adarms_cond=adarms_cond,
                        **kwargs)
        l = self.self_attn.layer_idx
        rec = V.record
        residual = hidden_states
        u, gate = self.input_layernorm(hidden_states, adarms_cond)
        if (l, "attn") in V.reuse and V.tok is None:
            a = V.src[(l, "attn")]
            if V.kv == "stale":
                k, v = V.src[(l, "k")], V.src[(l, "v")]
            else:
                sa = self.self_attn
                shp = (*u.shape[:-1], -1, sa.head_dim)
                k = sa.k_proj(u).view(shp).transpose(1, 2)
                v = sa.v_proj(u).view(shp).transpose(1, 2)
                cos, sin = position_embeddings
                _, k = mg.apply_rotary_pos_emb(k, k, cos, sin)
            past_key_value.update(k, v, l, {"sin": position_embeddings[1], "cos": position_embeddings[0],
                                            "cache_position": cache_position})
            V.count[(l, "attn")] = V.count.get((l, "attn"), 0) + 1
        elif (l, "attn") in V.reuse:  # token-group reuse (V.tok): stale K/V of reused tokens enter the attention
            a = _attn_tok(self.self_attn, u, attention_mask, past_key_value, cache_position, position_embeddings, l)
        else:
            a = self.self_attn(hidden_states=u, attention_mask=attention_mask, position_ids=position_ids,
                               past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache,
                               cache_position=cache_position, position_embeddings=position_embeddings, **kwargs)[0]
        if rec is not None:
            rec[(l, "attn")] = a
            rec[(l, "k")], rec[(l, "v")] = past_key_value[l]
        hidden_states = mg._gated_residual(residual, a, gate)
        residual = hidden_states
        u2, gate = self.post_attention_layernorm(hidden_states, adarms_cond)
        if (l, "mlp") in V.reuse and V.tok is None:
            h = V.src[(l, "mlp")]
            V.count[(l, "mlp")] = V.count.get((l, "mlp"), 0) + 1
        else:
            h = self.mlp(u2)
            if (l, "mlp") in V.reuse:
                h = _mix(V.src[(l, "mlp")], h)
        if rec is not None:
            rec[(l, "mlp")] = h
        hidden_states = mg._gated_residual(residual, h, gate)
        return (hidden_states,)

    return forward


def install(policy):
    """exp2 hooks first (expert layers), then the VLM-layer patch on top; flag the 18 PaliGemma LM layers."""
    X.install(policy)
    if not _ORIG:
        _ORIG["layer"] = mg.GemmaDecoderLayer.forward
        mg.GemmaDecoderLayer.forward = _vlm_forward(_ORIG["layer"])
    for layer in policy.model.paligemma_with_expert.paligemma.language_model.layers:
        layer._x4_vlm = True


def set_reuse(reuse=(), kv="stale", src=None, tok=None, record=None, active=True):
    V.active = active
    V.reuse = frozenset(tuple(c) for c in reuse)
    V.kv = kv
    V.src = src
    V.tok = tok
    V.record = record
    V.count = {}


@torch.no_grad()
def prefix(policy, batch, reuse=(), kv="stale", src=None, tok=None, record=False):
    """Prefix forward (same ops as X.prefix_state) with VLM reuse. Returns (pstate, rec | None, info)."""
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    return prefix_from(policy, images, img_masks, tokens, masks, reuse, kv, src, tok, record)


@torch.no_grad()
def prefix_from(policy, images, img_masks, tokens, masks, reuse=(), kv="stale", src=None, tok=None, record=False):
    """prefix() from preprocessed images / tokens (the arguments of PI05Pytorch.sample_actions)."""
    model = policy.model
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
    att2 = m5.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4 = model._prepare_attention_masks_4d(att2)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    rec = {} if record else None
    set_reuse(reuse, kv, src, tok, rec, active=True)
    try:
        _, pkv = model.paligemma_with_expert.forward(attention_mask=att4, position_ids=pos, past_key_values=None,
                                                     inputs_embeds=[prefix_embs, None], use_cache=True)
    finally:
        cnt = dict(V.count)
        set_reuse(active=False)
    if rec is not None:
        rec["emb"] = prefix_embs
    info = {"n_img": len(images), "img_masks": torch.stack(img_masks, 1), "pad": prefix_pad_masks, "count": cnt}
    return (prefix_pad_masks, pkv), rec, info


def groups(info, n_tok_img=256):
    """Token groups of the prefix: per camera slot and language(+state) tokens -> {name: bool [T]}."""
    T = info["pad"].shape[1]
    out = {}
    for i in range(info["n_img"]):
        g = torch.zeros(T, dtype=torch.bool, device=info["pad"].device)
        g[i * n_tok_img:(i + 1) * n_tok_img] = True
        out[f"img{i}"] = g
    g = torch.zeros(T, dtype=torch.bool, device=info["pad"].device)
    g[info["n_img"] * n_tok_img:] = True
    out["lang"] = g
    return out


@torch.no_grad()
def act(policy, pstate, noise):
    X.set_plan(active=True)  # expert hooks on, no expert reuse
    out = X.chunk_from_x(X.denoise(policy, pstate, noise.clone()))
    X.set_plan(active=False)
    return out


# ----------------------------------------------------------------------------------------------------------- MACs
def mac_table(policy, T=968, n_img=3):
    """Multiply-accumulates per policy call (batch 1). VLM = Gemma-2B prefix over all T tokens (pads included: they are
    computed). SigLIP per camera slot. Expert = exp2 FLOPS model x 10 steps."""
    tc = policy.model.paligemma_with_expert.paligemma.config.text_config
    vc = policy.model.paligemma_with_expert.paligemma.config.vision_config
    D, F, H, KV, hd = tc.hidden_size, tc.intermediate_size, tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
    layer = {"q": T * D * H * hd, "kv": 2 * T * D * KV * hd, "core": 2 * H * T * T * hd, "o": T * H * hd * D,
             "mlp": 3 * T * D * F}
    layer["attn"] = layer["q"] + layer["kv"] + layer["core"] + layer["o"]
    layer["attn_fresh_kv_saving"] = layer["attn"] - layer["kv"]
    vD, vF, vL = vc.hidden_size, vc.intermediate_size, vc.num_hidden_layers
    nt = (vc.image_size // vc.patch_size) ** 2
    sig_layer = 4 * nt * vD * vD + 2 * nt * nt * vD + 2 * nt * vD * vF
    sig = nt * vc.patch_size ** 2 * 3 * vD + vL * sig_layer + nt * vD * D   # patch embed + layers + projector
    vlm = tc.num_hidden_layers * (layer["attn"] + layer["mlp"])
    expert = X.FLOPS["per_step"] * 10
    tot = vlm + n_img * sig + expert
    return {"T": T, "n_img": n_img, "vlm_layer": layer, "vlm": vlm, "siglip_per_image": sig, "siglip": n_img * sig,
            "expert": expert, "total": tot, "dims": {"D": D, "F": F, "H": H, "KV": KV, "hd": hd, "L": tc.num_hidden_layers,
                                                   "vD": vD, "vF": vF, "vL": vL, "v_tokens": nt}}


def cell_mac(mt, m, kv="stale"):
    lay = mt["vlm_layer"]
    if m == "mlp":
        return lay["mlp"]
    return lay["attn"] if kv == "stale" else lay["attn_fresh_kv_saving"]
