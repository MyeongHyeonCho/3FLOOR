"""GR00T N1.7 LIBERO-10 closed-loop success rate with step reduction vs module reuse (user request 2026-12-05 ~21:05:
"GR00T 성공률도 돌려줘 ... step 생략과 연산 생략 중에 뭐가 더 나은지 사이트에 정리"). Training-free.

ONE model in one process; one PolicyServer thread per (config, worker) on its own port; every model call runs under one
lock with that config applied (number of flow steps or a reuse plan from results/configs.json), so all configs share the
same weights and GPU. Noise: torch.manual_seed(worker * 100000 + episode_in_worker * 1000 + call) right before each call,
so the same episode slot of every config starts from the same noise (paired), until trajectories diverge.

The reuse hook is groot_reuse.install (branch outputs of attn1 / ff per DiT block); the flow-step index is read from the
DiT timestep (t_disc = int(k / N * buckets) -> k = round(t_disc * N / buckets)). --check verifies at start, on saved test
observations, that the served path equals groot_reuse.denoise (bit-exact) for every config.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import torch

E = Path(__file__).resolve().parent
sys.path.insert(0, str(E))
ap = argparse.ArgumentParser()
ap.add_argument("--configs", required=True)        # comma list; base4 = default model
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--base-port", type=int, default=5720)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()

import groot_reuse as GR  # noqa: E402
from transformers.feature_extraction_utils import BatchFeature  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper  # noqa: E402
from gr00t.policy.server_client import PolicyServer  # noqa: E402

policy, head, nl = GR.load_policy()
N0 = head.num_inference_timesteps
_orig_dit_fwd = head.model.forward


def _dit_fwd(*args, **kw):
    GR.CTX.step = int(round(float(kw["timestep"][0]) * head.num_inference_timesteps / head.num_timestep_buckets))
    return _orig_dit_fwd(*args, **kw)


head.model.forward = _dit_fwd
CFG = {c["name"]: c for c in json.loads((GR.RES / "configs.json").read_text())}
CFG["base4"] = {"name": "base4", "family": "base", "saved": 0.0}
names = a.configs.split(",")
LOCK = threading.Lock()


def apply(c):
    if c["family"] == "S":
        head.num_inference_timesteps = int(c["steps"])
        GR.set_plan(active=False)
    elif c["family"] == "base":
        head.num_inference_timesteps = N0
        GR.set_plan(active=False)
    else:
        head.num_inference_timesteps = N0
        GR.set_plan(plan=[tuple(x) for x in c["plan"]])


def unapply():
    head.num_inference_timesteps = N0
    GR.set_plan(active=False)


def check():
    ents = GR.split()["test"][:4]
    d = GR.prep(policy, ents)
    out = {}
    for n in names:
        c = CFG[n]
        with torch.inference_mode():
            apply(c)
            torch.manual_seed(7)
            ref = head.get_action(BatchFeature(data=dict(d["bo"].items())), d["ai"])["action_pred"]
            torch.manual_seed(7)
            noise = torch.randn(ref.shape, dtype=ref.dtype, device=ref.device)
            apply(c)
            mine = GR.denoise(head, dict(d, noise=noise), n_steps=head.num_inference_timesteps)
            unapply()
        out[n] = float((ref - mine).abs().max())
    GR.status(f"exp3 SR server check (served path vs groot_reuse.denoise, 4 test calls): {out}")
    assert all(v == 0.0 for v in out.values()), out


class CfgPolicy(Gr00tSimPolicyWrapper):
    def __init__(self, pol, cfg, worker):
        super().__init__(pol)
        self.cfg, self.worker, self.ep, self.calls = cfg, worker, -1, 0

    def get_action(self, observation, options=None):
        with LOCK:
            apply(self.cfg)
            torch.manual_seed(self.worker * 100000 + max(self.ep, 0) * 1000 + self.calls)
            self.calls += 1
            try:
                return super().get_action(observation, options)
            finally:
                unapply()

    def reset(self, options=None):
        self.ep += 1
        self.calls = 0
        return super().reset(options)


if a.check:
    check()


def serve(n, w, port):
    with PolicyServer(policy=CfgPolicy(policy, CFG[n], w), host="127.0.0.1", port=port) as server:
        server.run()


ths = []
for i, n in enumerate(names):
    for w in range(a.workers):
        port = a.base_port + i * a.workers + w
        t = threading.Thread(target=serve, args=(n, w, port), daemon=True)
        t.start()
        ths.append(t)
        print(f"[sr] {n} worker {w} on port {port}", flush=True)
print("SR server ready", flush=True)
for t in ths:
    t.join()
