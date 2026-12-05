"""exp4 V4: closed-loop success rate of VLM-side savings in pi0.5 (LIBERO, the exp2 160-episode set: Spatial 10 tasks x
init 0-9 + libero_10 tasks 0/8/9 x init 0-19; same episode seeds and per-call noise as exp2, so results pair with exp2's
base10 on the same GPU).

Configs (fixed 2026-12-05 ~23:05 after the offline test, before any SR episode):
  free_exact : prefix on valid tokens only (empty 3rd camera slot and language padding dropped). Mathematically exact;
               offline action MSE 9e-6 median = below the bf16 batch-shape floor 1.5e-5. Saves ~30 % of the call.
  VA_p3      : VLM layer 16 attn (fresh k/v) + MLP from the last fully computed call; at most 2 reuse calls in a row
               (compute, reuse, reuse, ...). 4.4 % of the call per reused call (~2.9 % average). Offline 2.6e-5 / 5.5e-5.
  VB_p2      : VA + layers 14/15 MLP, every other call (compute, reuse, ...). 12.1 % per reused call (~6 % average).
               Offline 6.5e-4 (c-1).
  skip20     : n_action_steps 20 instead of 10 (half the policy calls; policy-level counterpart of step reduction).
The first call of every episode is always computed. The served path with no saving is checked bit-exact against the
original sample_actions at start.

    python sr_vlm.py <config> [<config> ...]     -> results/sr/<config>/episodes.jsonl (resumable)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import torch

import v4core as V4

X = V4.X
sys.path.insert(0, str(X.HERE))
import rollout_eval as RE  # noqa: E402  (exp2 episode loop, episode list, seeds)

OUT = V4.E / "results" / "sr"
VA = [(16, "mlp"), (16, "attn")]
VB = VA + [(14, "mlp"), (15, "mlp")]
CFGS = {
    "free_exact": {"free": True},
    "VA_p3": {"cells": VA, "maxc": 2},
    "VB_p2": {"cells": VB, "maxc": 1},
    "skip20": {"n_action_steps": 20},
    "base_check": {},
}
STATE = {"rec": None, "consec": 0, "calls": 0, "reused": 0}


def make_sample(policy, cfg):
    model = policy.model

    @torch.no_grad()
    def sample_actions(images, img_masks, tokens, masks, noise=None, num_steps=None, **kw):
        num_steps = num_steps or model.config.num_inference_steps
        if cfg.get("free"):
            keep = [i for i, m in enumerate(img_masks) if bool(m.all())]
            nl = int(masks.sum())
            assert tokens.shape[0] == 1 and bool(masks[:, :nl].all())
            images, img_masks, tokens, masks = [images[i] for i in keep], [img_masks[i] for i in keep], tokens[:, :nl], masks[:, :nl]
        cells = cfg.get("cells")
        reuse = bool(cells) and STATE["rec"] is not None and STATE["consec"] < cfg["maxc"]
        if reuse:
            ps, _, _ = V4.prefix_from(policy, images, img_masks, tokens, masks, reuse=cells, kv="fresh", src=STATE["rec"])
            STATE["consec"] += 1
            STATE["reused"] += 1
        else:
            ps, rec, _ = V4.prefix_from(policy, images, img_masks, tokens, masks, record=bool(cells))
            if cells:
                STATE["rec"] = {k: v for k, v in rec.items() if isinstance(k, tuple) and k[0] in {c[0] for c in cells}}
                STATE["consec"] = 0
        STATE["calls"] += 1
        X.set_plan(active=False)
        return X.denoise(policy, ps, noise, 0, num_steps)

    return sample_actions


def check(policy):
    """Served path (no saving) == original sample_actions, bit-exact, on 2 saved calls."""
    ents = [e for e in X.load_obs_index()][:2]
    out = []
    for e in ents:
        inp, noise, _ = X.load_call(e)
        batch = X.unpack_batch(inp)
        args = X._inputs(policy, batch)
        with torch.inference_mode():
            X.set_plan(active=False)
            ref = model_orig(*args, noise=noise.cuda().clone(), num_steps=10)
            mine = make_sample(policy, {})(*args, noise=noise.cuda().clone(), num_steps=10)
        out.append(float((ref - mine).abs().max()))
    V4.status(f"V4 SR check (served path vs original sample_actions): {out}")
    assert all(v == 0.0 for v in out), out


def reset_state():
    STATE.update(rec=None, consec=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", choices=list(CFGS))
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N episodes, written under results/sr_smoke")
    a = ap.parse_args()
    global OUT
    if a.limit:
        OUT = V4.E / "results" / "sr_smoke"
    X.set_determinism()
    policy, pre, post, env_pre, env_post = X.build_policy()
    V4.install(policy)
    global model_orig
    model_orig = policy.model.sample_actions
    check(policy)
    orig_reset = policy.reset

    def reset():
        reset_state()
        return orig_reset()

    policy.reset = reset
    for name in a.configs:
        cfg = CFGS[name]
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        f = d / "episodes.jsonl"
        done = set()
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                done.add((r["suite"], r["task"], r["init"]))
        todo = [e for e in RE.EPISODES[: a.limit or None] if e not in done]
        V4.status(f"V4 SR {name}: {len(todo)}/{len(RE.EPISODES)} episodes to go (GPU{os.environ.get('EXP4_GPU')})")
        policy.config.n_action_steps = int(cfg.get("n_action_steps", 10))
        policy.model.sample_actions = make_sample(policy, cfg)
        X.set_plan(active=False)
        (d / "config.json").write_text(json.dumps({"name": name, **{k: v for k, v in cfg.items()}, "gpu": os.environ.get("EXP4_GPU")}, indent=1))
        for n, (suite, task, init) in enumerate(todo):
            STATE.update(calls=0, reused=0)
            rec, _, _ = RE.episode(policy, pre, post, env_pre, env_post, suite, task, init, keep_frames=False)
            rec.update({"config": name, "vlm_calls": STATE["calls"], "vlm_reused_calls": STATE["reused"],
                        "finished": dt.datetime.now().isoformat(timespec="seconds")})
            with open(f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if (n + 1) % 20 == 0:
                V4.status(f"V4 SR {name}: {n + 1}/{len(todo)} episodes")
        V4.status(f"V4 SR {name}: DONE")
        policy.model.sample_actions = model_orig
        policy.config.n_action_steps = 10


if __name__ == "__main__":
    main()
