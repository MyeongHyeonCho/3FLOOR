"""Latency of pi0.5 inference with a static reuse map, for Jetson Thor (or any CUDA GPU).

    python measure_latency.py --map maps/<name>.json [--compile max-autotune] [--iters 50] [--out result.json]
    python measure_latency.py --steps 10          # dense baseline (no map)
    python measure_latency.py --steps 6           # step-reduction baseline (S6)
    python measure_latency.py --map maps/final_map.json --exact-opts all   # + exact optimizations (see pi05_reuse_map)

Measures per inference call, CUDA-event timed and synchronized: VLM = image preprocessing + prefix (SigLIP + Gemma 2B
prefill), expert = the denoising loop (action expert), total = both. Inputs: sample_obs.pt (3 saved LIBERO policy
inputs + fixed noise from Hinton) or --synthetic. Compile: prefix and expert loop are compiled separately so they can be
timed separately; the first calls (compile + autotune) are excluded as warm-up.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pi05_reuse_map as R  # noqa: E402

CKPT = "lerobot/pi05_libero_finetuned"


def load_policy(device="cuda"):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvCfg
    from lerobot.policies.factory import make_policy

    pcfg = PreTrainedConfig.from_pretrained(CKPT)
    pcfg.pretrained_path = CKPT
    pcfg.device = device
    pcfg.compile_model = False  # compilation is done by pi05_reuse_map (prefix / expert separately)
    policy = make_policy(cfg=pcfg, env_cfg=LiberoEnvCfg(task="libero_spatial", task_ids=[0]))
    policy.eval()
    return policy


def inputs(policy, args):
    if args.synthetic:
        dev = "cuda"
        batch = {"observation.images.image": torch.rand(1, 3, 256, 256, device=dev),
                 "observation.images.image2": torch.rand(1, 3, 256, 256, device=dev),
                 "observation.state": torch.randn(1, 8, device=dev),
                 "observation.language.tokens": torch.randint(0, 1000, (1, 200), device=dev),
                 "observation.language.attention_mask": torch.ones(1, 200, dtype=torch.bool, device=dev)}
        return [(batch, torch.randn(1, 50, 32, device=dev))]
    d = torch.load(HERE / "sample_obs.pt", weights_only=False)
    out = []
    for c in d:
        batch = {}
        for k, v in c["inputs"].items():
            if isinstance(v, dict) and "u8" in v:
                batch[k] = v["u8"].cuda().float() / 255
            elif torch.is_tensor(v):
                batch[k] = v.cuda()
        out.append((batch, c["noise"].cuda()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=None)
    ap.add_argument("--steps", type=int, default=None, help="dense run with this many denoise steps (no map)")
    ap.add_argument("--compile", default=None, help="torch.compile mode, e.g. max-autotune / reduce-overhead")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--exact-opts", default=None, help="'all' or comma list of const_time,drop_empty_cams,trim_lang")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    policy = load_policy()
    if a.map:
        rmap = R.load_map(a.map)
    else:
        rmap = {"num_steps": a.steps or policy.config.num_inference_steps, "map": {}}
    t0 = time.time()
    R.apply_reuse_map(policy, rmap, compile_mode=a.compile, exact_opts=a.exact_opts)
    model = policy.model
    data = inputs(policy, a)

    def one(batch, noise):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        ev[0].record()
        images, img_masks = policy._preprocess_images(batch)
        ppm, pkv = model._reuse_prefix_fn(images, img_masks, batch["observation.language.tokens"],
                                          batch["observation.language.attention_mask"])
        ev[1].record()
        x = model._reuse_expert_fn(ppm, pkv, noise.clone())
        ev[2].record()
        torch.cuda.synchronize()
        prefix_lens.add(int(ppm.shape[1]))
        return ev[0].elapsed_time(ev[1]), ev[1].elapsed_time(ev[2]), x

    prefix_lens = set()

    vlm, exp, tot = [], [], []
    with torch.inference_mode():
        for i in range(a.warmup):
            one(*data[i % len(data)])
        warm_s = time.time() - t0
        for i in range(a.iters):
            v, e, _ = one(*data[i % len(data)])
            vlm.append(v)
            exp.append(e)
            tot.append(v + e)
    cells = sum(len(ms) for ls in rmap["map"].values() for ms in ls.values())

    def s(x):
        return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "mean": float(np.mean(x))}

    tegra = Path("/etc/nv_tegra_release")
    res = {"map": a.map, "map_name": rmap.get("name"), "saved_nominal": rmap.get("saved_nominal"),
           "num_steps": rmap["num_steps"], "reused_cells": cells, "compile": a.compile or "eager",
           "exact_opts": list(getattr(model, "_reuse_exact_opts", ())), "prefix_tokens": sorted(prefix_lens),
           "jetson": tegra.read_text().strip() if tegra.exists() else None,
           "iters": a.iters, "warmup_calls": a.warmup, "warmup_and_compile_s": warm_s, "inputs": "synthetic" if a.synthetic else "sample_obs.pt",
           "device": torch.cuda.get_device_name(0), "host": platform.node(), "torch": torch.__version__,
           "vlm_ms": s(vlm), "expert_ms": s(exp), "total_ms": s(tot)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
