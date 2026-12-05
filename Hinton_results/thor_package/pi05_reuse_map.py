"""Static module-reuse map for lerobot pi0.5 (training-free), compile-friendly.

    from pi05_reuse_map import load_map, apply_reuse_map, remove_reuse_map
    apply_reuse_map(policy, load_map("reuse_map.json"))      # policy = lerobot PI05Policy
    policy.predict_action_chunk(batch)                       # same API as before

What it does
- Replaces `policy.model.sample_actions` (instance attribute) with a functional re-implementation of the same
  denoising loop: prefix KV once, then `num_steps` Euler steps through the 18 action-expert layers.
- In step k, layer l, module m in the map, the branch output (attention branch = q/k/v proj + RoPE + attention + o_proj,
  or MLP) is NOT computed; the output of the most recent computed step of that layer/module is used. adaRMS norms
  (scale/shift/gate of step k), gated residuals, embeddings and the output projection are always computed.
- The map is static (Python constants unrolled in the loop) and the cache is a local list of tensors, so the function
  has no global state: torch.compile sees a fixed graph per call (SmoothCache-style). With an empty map the output is
  bit-identical to lerobot's sample_actions (checked on RTX PRO 5000, eager).

Map JSON: {"num_steps": 10, "map": {"<step>": {"<layer>": ["attn"|"mlp", ...]}},
           "guards": {"always_compute_steps": [0, 9], "max_consecutive_reuse": 2}, ...}

Exact (mathematically output-preserving) options, off by default: apply_reuse_map(..., exact_opts="all" | "a,b")
- const_time:      the adaRMS condition depends only on the timestep, and the 10 timesteps are fixed, so the time MLP
                   and every adaRMS modulation (scale/shift/gate = dense(cond), 37 norms, float32 weights, ~466 MB per
                   step, estimated) are precomputed once at apply time (10 x 37 x 3072 float32 = 4.5 MB table). The
                   suffix masks / positions / 4D mask are built once per call instead of once per step.
- drop_empty_cams: image slots whose mask is False for the whole batch (LIBERO ckpt: empty_cameras=1, a -1 image) are
                   not run through SigLIP and the prefill (256 tokens). Masked tokens are never attended to and do not
                   advance position ids, so the valid tokens see the same computation.
- trim_lang:       trailing language padding (mask False) is cut to a multiple of LANG_BUCKET tokens (LIBERO: 136-156
                   valid of 200). Same argument as above.
Only GEMM shapes change (bf16 rounding may differ slightly); check_exact_opts.py measures the difference.
"""

from __future__ import annotations

import json
import types

import torch
from transformers.models.gemma import modeling_gemma as mg

from lerobot.policies.pi05 import modeling_pi05 as m5

EXACT_OPTS = ("const_time", "drop_empty_cams", "trim_lang")
LANG_BUCKET = 16


def parse_opts(exact_opts) -> frozenset:
    if not exact_opts:
        return frozenset()
    if isinstance(exact_opts, str):
        exact_opts = EXACT_OPTS if exact_opts == "all" else [x for x in exact_opts.split(",") if x]
    bad = set(exact_opts) - set(EXACT_OPTS)
    if bad:
        raise ValueError(f"unknown exact_opts {sorted(bad)}; choose from {EXACT_OPTS} or 'all'")
    return frozenset(exact_opts)


def load_map(path: str) -> dict:
    d = json.loads(open(path).read())
    validate(d)
    return d


def validate(d: dict):
    n = int(d["num_steps"])
    g = d.get("guards", {})
    always = set(g.get("always_compute_steps", [0, n - 1]))
    maxc = g.get("max_consecutive_reuse", 2)
    maxc = n if maxc is None else int(maxc)  # None = no limit (threshold-sweep maps, stage 5)
    runs: dict = {}
    for k in range(n):
        layers = d["map"].get(str(k), {})
        if layers and k in always:
            raise ValueError(f"step {k} must always be computed")
        for l in range(64):
            for m in ("attn", "mlp"):
                key = (l, m)
                runs[key] = runs.get(key, 0) + 1 if m in layers.get(str(l), []) else 0
                if runs[key] > maxc:
                    raise ValueError(f"layer {l} {m}: more than {maxc} consecutive reused steps at step {k}")


def _flags(d: dict, n_layers: int):
    n = int(d["num_steps"])
    out = []
    for k in range(n):
        layers = d["map"].get(str(k), {})
        out.append(tuple((("attn" in layers.get(str(l), [])), ("mlp" in layers.get(str(l), []))) for l in range(n_layers)))
    return n, tuple(out)


def _ada_norm(norm, x, mod):
    """GemmaRMSNorm.forward(x, cond) with modulation = norm.dense(cond) given (precomputed)."""
    dtype = x.dtype
    normed = norm._norm(x)
    if x.dim() == 3:
        mod = mod.unsqueeze(1)
    scale, shift, gate = torch.chunk(mod, 3, dim=-1)
    normed = normed * (1 + scale.to(torch.float32)) + shift.to(torch.float32)
    return normed.to(dtype), gate.to(dtype)


@torch.no_grad()
def time_tables(model, num_steps: int, device):
    """Per step: (input_layernorm mods [L x (1, 3D)], post_attention_layernorm mods, final norm mod), computed with the
    model's own embed_suffix time path and norm.dense, so values equal the per-step computation (batch 1)."""
    gm = model.paligemma_with_expert.gemma_expert.model
    dt = -1.0 / num_steps
    out = []
    for step in range(num_steps):
        timestep = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(1)
        dummy = torch.zeros(1, model.config.chunk_size, model.config.max_action_dim, dtype=torch.float32, device=device)
        _, _, _, cond = model.embed_suffix(dummy, timestep)
        out.append(([ly.input_layernorm.dense(cond) for ly in gm.layers],
                    [ly.post_attention_layernorm.dense(cond) for ly in gm.layers],
                    gm.norm.dense(cond)))
    return out


def _expert_forward(gm, inputs_embeds, att4d, position_ids, pkv, cond, flags, cache_a, cache_m, mods=None):
    """GemmaModel.forward (expert, use_cache=False, 4D mask) with per-layer reuse flags; returns final hidden + caches."""
    h = inputs_embeds
    if gm.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        h = h.to(torch.bfloat16)
    pe = gm.rotary_emb(h, position_ids)
    new_a, new_m = [], []
    for l, layer in enumerate(gm.layers):
        ra, rm = flags[l]
        res = h
        u, g = layer.input_layernorm(h, cond) if mods is None else _ada_norm(layer.input_layernorm, h, mods[0][l])
        a = cache_a[l] if ra else layer.self_attn(hidden_states=u, attention_mask=att4d, position_ids=position_ids,
                                                  past_key_value=pkv, use_cache=False, position_embeddings=pe)[0]
        h = mg._gated_residual(res, a, g)
        res = h
        u2, g = layer.post_attention_layernorm(h, cond) if mods is None else _ada_norm(layer.post_attention_layernorm, h, mods[1][l])
        mo = cache_m[l] if rm else layer.mlp(u2)
        h = mg._gated_residual(res, mo, g)
        new_a.append(a)
        new_m.append(mo)
    h, _ = gm.norm(h, cond) if mods is None else _ada_norm(gm.norm, h, mods[2])
    return h, new_a, new_m


def make_prefix_fn(model):
    def prefix(images, img_masks, tokens, masks):
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
        prefix_att_2d_masks = m5.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
        model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, pkv = model.paligemma_with_expert.forward(attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids,
                                                     past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
        return prefix_pad_masks, pkv
    return prefix


def make_expert_fn(model, reuse_map: dict | None, opts: frozenset = frozenset()):
    gm = model.paligemma_with_expert.gemma_expert.model
    n_layers = len(gm.layers)
    if reuse_map is None:
        reuse_map = {"num_steps": model.config.num_inference_steps, "map": {}}
    num_steps, flags = _flags(reuse_map, n_layers)
    if "const_time" in opts:
        tables = time_tables(model, num_steps, next(model.parameters()).device)

        def expert_const(prefix_pad_masks, pkv, noise):
            model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
            bsize = noise.shape[0]
            chunk = model.config.chunk_size
            dt = -1.0 / num_steps
            x_t = noise
            cache_a = [None] * n_layers
            cache_m = [None] * n_layers
            att4d = position_ids = None
            for step in range(num_steps):
                suffix_embs = model.action_in_proj(x_t)  # embed_suffix's action path (time path precomputed)
                if att4d is None:  # masks / positions / 4D mask: identical at every step -> once per call
                    suffix_pad_masks = torch.ones(bsize, chunk, dtype=torch.bool, device=noise.device)
                    suffix_att_masks = torch.tensor([1] + [0] * (chunk - 1), dtype=suffix_embs.dtype,
                                                    device=noise.device)[None, :].expand(bsize, chunk)
                    prefix_len = prefix_pad_masks.shape[1]
                    prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(bsize, chunk, prefix_len)
                    suffix_att_2d_masks = m5.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
                    full = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
                    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
                    position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
                    att4d = model._prepare_attention_masks_4d(full)
                h, cache_a, cache_m = _expert_forward(gm, suffix_embs, att4d, position_ids, pkv, None, flags[step],
                                                      cache_a, cache_m, mods=tables[step])
                suffix_out = h[:, -chunk:].to(dtype=torch.float32)
                v_t = model.action_out_proj(suffix_out)
                x_t = x_t + dt * v_t
            return x_t

        return expert_const, num_steps

    def expert(prefix_pad_masks, pkv, noise):
        model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
        bsize = noise.shape[0]
        dt = -1.0 / num_steps
        x_t = noise
        cache_a = [None] * n_layers
        cache_m = [None] * n_layers
        for step in range(num_steps):
            time = 1.0 + step * dt
            timestep = torch.tensor(time, dtype=torch.float32, device=noise.device).expand(bsize)
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(x_t, timestep)
            suffix_len = suffix_pad_masks.shape[1]
            prefix_len = prefix_pad_masks.shape[1]
            prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(bsize, suffix_len, prefix_len)
            suffix_att_2d_masks = m5.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
            full = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
            prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
            position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
            att4d = model._prepare_attention_masks_4d(full)
            h, cache_a, cache_m = _expert_forward(gm, suffix_embs, att4d, position_ids, pkv, adarms_cond, flags[step],
                                                  cache_a, cache_m)
            suffix_out = h[:, -model.config.chunk_size:].to(dtype=torch.float32)
            v_t = model.action_out_proj(suffix_out)
            x_t = x_t + dt * v_t
        return x_t

    return expert, num_steps


def trim_inputs(images, img_masks, tokens, masks, opts: frozenset, bucket: int = LANG_BUCKET):
    """drop_empty_cams / trim_lang. Runs eager (data-dependent, a few small host syncs) before the compiled prefix."""
    if "drop_empty_cams" in opts:
        keep = [i for i, m in enumerate(img_masks) if bool(m.any())]
        if keep and len(keep) < len(img_masks):
            images = [images[i] for i in keep]
            img_masks = [img_masks[i] for i in keep]
    if "trim_lang" in opts:
        n = tokens.shape[1]
        lb = min(n, -(-int(masks.sum(dim=1).max()) // bucket) * bucket)
        if lb < n and not bool(masks[:, lb:].any()):
            tokens, masks = tokens[:, :lb], masks[:, :lb]
    return images, img_masks, tokens, masks


def _clone_cache(pkv):
    """Copy of a transformers DynamicCache (4.53: key_cache/value_cache lists; newer: layers[].keys/values)."""
    import copy
    c = copy.copy(pkv)
    if hasattr(pkv, "key_cache"):
        c.key_cache = [t.clone() for t in pkv.key_cache]
        c.value_cache = [t.clone() for t in pkv.value_cache]
    elif hasattr(pkv, "layers"):
        c.layers = []
        for lay in pkv.layers:
            nl = copy.copy(lay)
            nl.keys, nl.values = lay.keys.clone(), lay.values.clone()
            c.layers.append(nl)
    return c


def _uses_cudagraphs(mode: str | None) -> bool:
    return bool(mode) and mode in ("reduce-overhead", "max-autotune")


def apply_reuse_map(policy, reuse_map: dict | None, compile_mode: str | None = None, exact_opts=None):
    """Install the map on policy.model (instance level). compile_mode e.g. "max-autotune" compiles prefix and expert
    loop separately (so they can be timed separately).

    With a CUDA-graph mode (max-autotune / reduce-overhead) the outputs of a compiled call live in static CUDA-graph
    buffers that the next call overwrites. The prefix outputs (pad mask, KV cache) are passed to a second compiled
    function, so each call starts a new CUDA-graph step and the outputs are copied out of the graph buffers
    (KV ~18 MB per call, estimated; done in both prefix and expert timing).

    exact_opts: None (default, unchanged behaviour) or "all" / "const_time,drop_empty_cams,trim_lang" (see module doc).
    With drop_empty_cams / trim_lang the prefix length can take a few values (language buckets); each is compiled
    statically (dynamic=False) during warm-up."""
    model = policy.model
    opts = parse_opts(exact_opts)
    prefix_raw = make_prefix_fn(model)
    expert_raw, num_steps = make_expert_fn(model, reuse_map, opts)
    prefix, expert = prefix_raw, expert_raw
    if compile_mode:
        ckw = {"dynamic": False} if opts & {"drop_empty_cams", "trim_lang"} else {}
        prefix_c = torch.compile(prefix_raw, mode=compile_mode, **ckw)
        expert_c = torch.compile(expert_raw, mode=compile_mode, **ckw)
        if _uses_cudagraphs(compile_mode):
            def prefix(images, img_masks, tokens, masks):
                torch.compiler.cudagraph_mark_step_begin()
                ppm, pkv = prefix_c(images, img_masks, tokens, masks)
                return ppm.clone(), _clone_cache(pkv)

            def expert(prefix_pad_masks, pkv, noise):
                torch.compiler.cudagraph_mark_step_begin()
                return expert_c(prefix_pad_masks, pkv, noise).clone()
        else:
            prefix, expert = prefix_c, expert_c

    if opts & {"drop_empty_cams", "trim_lang"}:
        prefix_inner = prefix

        def prefix(images, img_masks, tokens, masks):
            return prefix_inner(*trim_inputs(images, img_masks, tokens, masks, opts))

    def sample_actions(self, images, img_masks, tokens, masks, noise=None, num_steps_arg=None, **kwargs):
        if noise is None:
            noise = self.sample_noise((tokens.shape[0], self.config.chunk_size, self.config.max_action_dim), tokens.device)
        ppm, pkv = prefix(images, img_masks, tokens, masks)
        return expert(ppm, pkv, noise)

    model._reuse_prefix_fn, model._reuse_expert_fn = prefix, expert
    model._reuse_exact_opts = tuple(sorted(opts))
    model.sample_actions = types.MethodType(sample_actions, model)
    model.config.num_inference_steps = num_steps
    return policy


def remove_reuse_map(policy):
    if "sample_actions" in policy.model.__dict__:
        del policy.model.__dict__["sample_actions"]
    return policy
