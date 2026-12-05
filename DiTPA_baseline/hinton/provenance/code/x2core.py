"""exp2 core: policy loading, saved-observation IO, expert-layer hooks (record / reuse), denoising driver, FLOPs model.

Hooks are class-level patches of transformers' GemmaDecoderLayer.forward, active only for layers flagged `_x2_expert`
(the 18 action-expert layers) and only while CTX.active. With no reuse the patched forward performs exactly the same ops
in the same order as the original (checked bit-exact by check_exact()).

Reuse cells are (step k, layer l, module m), m in {"attn", "mlp"}:
  attn = whole attention branch: q/k/v proj + RoPE + attention core + o_proj (output taken BEFORE the gated residual)
  mlp  = gate/up/down MLP output (before the gated residual)
The adaRMS norms (scale/shift/gate from the step's time condition), the gated residuals and everything outside the
layers are always computed. "QKV-only" reuse is not a separate cell: q/k/v of the action tokens are the only inputs of
the attention core besides the step-invariant prefix KV, so reusing q/k/v gives exactly the attn-branch output of the
previous step while saving less (see 00_recon.md).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "src"))

from transformers.models.gemma import modeling_gemma as mg  # noqa: E402

from lerobot.policies.pi05 import modeling_pi05 as m5  # noqa: E402

CKPT = "lerobot/pi05_libero_finetuned"
MODULES = ("attn", "mlp")
N_LAYERS = 18
ACT_DIM = 7


# ----------------------------------------------------------------------------------------------------------- policy
def build_policy(device="cuda", n_action_steps=10, suite="libero_spatial", compile_model=False):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvCfg
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    import os
    cap = os.environ.get("EXP2_MEM_CAP_GIB")  # set for GPU0 runs (shared with other-user's jobs): torch allocator cap
    if cap and device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    pcfg = PreTrainedConfig.from_pretrained(CKPT)
    pcfg.pretrained_path = CKPT
    pcfg.device = device
    pcfg.n_action_steps = n_action_steps
    pcfg.compile_model = compile_model
    env_cfg = LiberoEnvCfg(task=suite, task_ids=[0])
    policy = make_policy(cfg=pcfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=pcfg, pretrained_path=CKPT,
        preprocessor_overrides={"device_processor": {"device": device}, "rename_observations_processor": {"rename_map": {}}},
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pcfg)
    install(policy)
    return policy, pre, post, env_pre, env_post


def set_determinism():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True


# ------------------------------------------------------------------------------------------------- observation IO
def pack_batch(batch: dict) -> dict:
    """Policy input (after pre-processors) -> CPU dict. Images in [0,1] that are exactly k/255 are stored as uint8."""
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.detach()
            if v.is_floating_point() and v.dim() == 4 and "image" in k:
                q = (v * 255).round()
                if torch.equal(q / 255, v):
                    out[k] = {"u8": q.to(torch.uint8).cpu()}
                    continue
            out[k] = v.cpu()
        else:
            out[k] = v
    return out


def unpack_batch(packed: dict, device="cuda") -> dict:
    out = {}
    for k, v in packed.items():
        if isinstance(v, dict) and "u8" in v:
            out[k] = (v["u8"].to(device).float() / 255)
        elif torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def collate(batches: list[dict]) -> dict:
    out = {}
    for k in batches[0]:
        if torch.is_tensor(batches[0][k]):
            out[k] = torch.cat([b[k] for b in batches], 0)
        else:
            out[k] = sum((list(b[k]) if isinstance(b[k], (list, tuple)) else [b[k]] for b in batches), [])
    return out


def load_obs_index(obs_dir: Path = HERE / "obs") -> list[dict]:
    """One entry per saved inference call: {file, idx, suite, task, init, call, env_step}."""
    idx = json.loads((obs_dir / "index.json").read_text())
    return idx["calls"]


_FILE_CACHE: dict = {}


def load_call(entry: dict, obs_dir: Path = HERE / "obs"):
    f = obs_dir / entry["file"]
    if f not in _FILE_CACHE:
        if len(_FILE_CACHE) > 8:
            _FILE_CACHE.clear()
        _FILE_CACHE[f] = torch.load(f, weights_only=False)
    rec = _FILE_CACHE[f]["calls"][entry["idx"]]
    return rec["inputs"], rec["noise"], rec["action_ref"]


# ---------------------------------------------------------------------------------------------------------- hooks
@dataclass
class Ctx:
    active: bool = False
    step: int = -1
    manual_step: bool = False      # offline driver sets step itself
    num_steps: int = 10
    # static plan: set of (k, l, m) to reuse (output of the most recent computed step of the same cell)
    plan: frozenset = frozenset()
    # online delta policy: reuse (l,m) at step k if relL1(u_k, u_last_computed) <= delta[m] (+ guards)
    delta: dict | None = None
    max_consec: int = 2
    # Q3: {(k,l,m): tensor} used instead of computing that cell
    override: dict = field(default_factory=dict)
    # state (per chunk / per driver run)
    cache: dict = field(default_factory=dict)        # (l,m) -> last computed output
    last_in: dict = field(default_factory=dict)      # (l,m) -> modulated input at last computed step
    consec: dict = field(default_factory=dict)       # (l,m) -> current consecutive reuse count (per sample tensor)
    reuse_count: dict = field(default_factory=dict)  # (l,m) -> per-sample number of reused steps (online) / int
    store: dict | None = None                        # if a dict: (k,l,m) -> output (baseline outputs for Q3)
    recorder: object = None                          # Q2 recorder (on_branch / sub-module hooks)

    def reset_chunk(self):
        self.step = -1
        self.cache = {}
        self.last_in = {}
        self.consec = {}
        self.reuse_count = {}


CTX = Ctx()
_ORIG = {}


def _rel_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """per-sample ||a-b||_1 / ||a||_1 (float32)."""
    a = a.float().flatten(1)
    b = b.float().flatten(1)
    return (a - b).abs().sum(1) / a.abs().sum(1).clamp_min(1e-12)


def _branch(self, k, l, mname, u, compute, raw=None):
    """Return the branch output for cell (k,l,mname); `u` is the modulated input, `compute()` the original op."""
    key = (l, mname)
    rec = CTX.recorder
    # Q3 override
    if (k, l, mname) in CTX.override:
        out = CTX.override[(k, l, mname)]
    elif CTX.delta is not None:
        out = _online(k, l, mname, u, compute)
    elif (k, l, mname) in CTX.plan and key in CTX.cache:
        out = CTX.cache[key]
        CTX.reuse_count[key] = CTX.reuse_count.get(key, 0) + 1
    else:
        out = compute()
        if CTX.plan:
            CTX.cache[key] = out
    if CTX.store is not None:
        CTX.store[(k, l, mname)] = out
    if rec is not None:
        rec.on_branch(k, l, mname, u, out, raw)
    return out


def _online(k, l, mname, u, compute):
    key = (l, mname)
    B = u.shape[0]
    last = CTX.num_steps - 1
    can = key in CTX.cache and 0 < k < last
    if can:
        d = _rel_l1(u, CTX.last_in[key])
        cons = CTX.consec.get(key, torch.zeros(B, device=u.device, dtype=torch.long))
        mask = (d <= CTX.delta[mname]) & (cons < CTX.max_consec)
    else:
        mask = torch.zeros(B, dtype=torch.bool, device=u.device)
    if bool(mask.all()) and B == 1:
        out = CTX.cache[key]  # real skip (rollouts, batch 1)
    else:
        fresh = compute()
        out = torch.where(mask.view(-1, *([1] * (fresh.dim() - 1))), CTX.cache[key], fresh) if can else fresh
    # update state per sample: computed samples refresh cache / last input
    if key in CTX.cache:
        m = mask.view(-1, *([1] * (out.dim() - 1)))
        CTX.cache[key] = torch.where(m, CTX.cache[key], out)
        mu = mask.view(-1, *([1] * (u.dim() - 1)))
        CTX.last_in[key] = torch.where(mu, CTX.last_in[key], u)
    else:
        CTX.cache[key] = out
        CTX.last_in[key] = u
    cons = CTX.consec.get(key, torch.zeros(B, device=u.device, dtype=torch.long))
    CTX.consec[key] = torch.where(mask, cons + 1, torch.zeros_like(cons))
    CTX.reuse_count[key] = CTX.reuse_count.get(key, torch.zeros(B, device=u.device, dtype=torch.long)) + mask.long()
    return out


def _layer_forward(orig):
    def forward(self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False,
                use_cache=False, cache_position=None, position_embeddings=None, adarms_cond=None, **kwargs):
        if not (CTX.active and getattr(self, "_x2_expert", False)):
            return orig(self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache,
                        cache_position=cache_position, position_embeddings=position_embeddings, adarms_cond=adarms_cond,
                        **kwargs)
        k, l = CTX.step, self.self_attn.layer_idx
        residual = hidden_states
        u, gate = self.input_layernorm(hidden_states, adarms_cond)

        def attn():
            return self.self_attn(hidden_states=u, attention_mask=attention_mask, position_ids=position_ids,
                                  past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache,
                                  cache_position=cache_position, position_embeddings=position_embeddings, **kwargs)[0]

        a = _branch(self, k, l, "attn", u, attn, residual)
        hidden_states = mg._gated_residual(residual, a, gate)
        residual = hidden_states
        u2, gate = self.post_attention_layernorm(hidden_states, adarms_cond)
        h = _branch(self, k, l, "mlp", u2, lambda: self.mlp(u2), residual)
        hidden_states = mg._gated_residual(residual, h, gate)
        return (hidden_states,)

    return forward


def install(policy):
    """Patch classes once, flag the expert layers."""
    if not _ORIG:
        _ORIG["layer"] = mg.GemmaDecoderLayer.forward
        mg.GemmaDecoderLayer.forward = _layer_forward(_ORIG["layer"])
        _ORIG["sample"] = m5.PI05Pytorch.sample_actions
        _ORIG["denoise"] = m5.PI05Pytorch.denoise_step

        def sample_actions(self, *a, **kw):
            CTX.reset_chunk()
            CTX.num_steps = kw.get("num_steps") or self.config.num_inference_steps
            return _ORIG["sample"](self, *a, **kw)

        def denoise_step(self, *a, **kw):
            if not CTX.manual_step:
                CTX.step += 1
            return _ORIG["denoise"](self, *a, **kw)

        m5.PI05Pytorch.sample_actions = sample_actions
        m5.PI05Pytorch.denoise_step = denoise_step
    for layer in policy.model.paligemma_with_expert.gemma_expert.model.layers:
        layer._x2_expert = True


def set_plan(plan=(), delta=None, max_consec=2, override=None, store=None, recorder=None, active=True):
    CTX.active = active
    CTX.plan = frozenset(tuple(c) for c in plan)
    CTX.delta = delta
    CTX.max_consec = max_consec
    CTX.override = override or {}
    CTX.store = store
    CTX.recorder = recorder
    CTX.reset_chunk()


# ------------------------------------------------------------------------------------------------- offline driver
@torch.no_grad()
def prefix_state(policy, batch):
    """Same ops as PI05Pytorch.sample_actions up to the prefix KV cache."""
    model = policy.model
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, tokens, masks)
    prefix_att_2d_masks = m5.make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    prefix_att_2d_masks_4d = model._prepare_attention_masks_4d(prefix_att_2d_masks)
    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(attention_mask=prefix_att_2d_masks_4d, position_ids=prefix_position_ids,
                                                 past_key_values=None, inputs_embeds=[prefix_embs, None], use_cache=True)
    return prefix_pad_masks, pkv


@torch.no_grad()
def denoise(policy, pstate, x, start_step=0, num_steps=10, keep_x=False):
    """Euler loop of sample_actions from `start_step` (x = x_t at that step). Returns final x (and x per step)."""
    model = policy.model
    prefix_pad_masks, pkv = pstate
    dt = -1.0 / num_steps
    bsize = x.shape[0]
    xs = {}
    CTX.manual_step = True
    CTX.num_steps = num_steps
    try:
        for step in range(start_step, num_steps):
            if keep_x:
                xs[step] = x
            CTX.step = step
            time = 1.0 + step * dt
            t = torch.tensor(time, dtype=torch.float32, device=x.device).expand(bsize)
            v = model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv, x_t=x, timestep=t)
            x = x + dt * v
    finally:
        CTX.manual_step = False
    return (x, xs) if keep_x else x


def chunk_from_x(x):
    return x[:, :, :ACT_DIM].float()


# ----------------------------------------------------------------------------------------------------- FLOPs model
def flops_model(n_act=50, n_prefix=968, width=1024, mlp=4096, heads=8, kv_heads=1, head_dim=256, layers=N_LAYERS,
                max_action_dim=32) -> dict:
    """Multiply-accumulates (MAC) per observation, action tokens only (the expert never processes prefix tokens)."""
    kv = n_prefix + n_act
    q = n_act * width * heads * head_dim
    kvp = 2 * n_act * width * kv_heads * head_dim
    core = 2 * heads * n_act * kv * head_dim           # QK^T and PV
    o = n_act * heads * head_dim * width
    mlpm = 3 * n_act * width * mlp
    norms = 2 * width * 3 * width                       # adaRMS dense(cond) x2 (per sample, not per token)
    per_layer = {"qkv": q + kvp, "core": core, "o_proj": o, "mlp": mlpm, "norm": norms}
    per_layer["attn"] = per_layer["qkv"] + per_layer["core"] + per_layer["o_proj"]
    step_other = n_act * max_action_dim * width * 2 + 2 * width * width + 3 * width * width  # in/out proj, time MLP, final norm
    per_step = layers * (per_layer["attn"] + per_layer["mlp"] + per_layer["norm"]) + step_other
    return {"per_layer": per_layer, "step_other": step_other, "per_step": per_step, "n_prefix": n_prefix, "n_act": n_act}


FLOPS = flops_model()


def saved_fraction(cells, num_steps=10) -> float:
    """Fraction of 10-step expert MACs removed by reusing `cells` [(k,l,m)]."""
    tot = FLOPS["per_step"] * num_steps
    return sum(FLOPS["per_layer"][m] for (_, _, m) in cells) / tot


def check_exact(policy, batch, noise, num_steps=10):
    """Bit-exactness of the hooked path vs the original sample_actions (no reuse)."""
    set_plan(active=False)
    ref = policy.model.sample_actions(*_inputs(policy, batch), noise=noise.clone(), num_steps=num_steps)
    set_plan(active=True)
    hooked = policy.model.sample_actions(*_inputs(policy, batch), noise=noise.clone(), num_steps=num_steps)
    ps = prefix_state(policy, batch)
    drv = denoise(policy, ps, noise.clone(), 0, num_steps)
    set_plan(active=False)
    return {"hooked_equal": bool(torch.equal(ref, hooked)), "driver_equal": bool(torch.equal(ref, drv)),
            "max_abs_driver": float((ref - drv).abs().max())}


def _inputs(policy, batch):
    images, img_masks = policy._preprocess_images(batch)
    return images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"]


def mse(a, b):
    """per-sample MSE over chunk (50 x 7, normalized action space)."""
    return ((a.float() - b.float()) ** 2).flatten(1).mean(1)


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))
