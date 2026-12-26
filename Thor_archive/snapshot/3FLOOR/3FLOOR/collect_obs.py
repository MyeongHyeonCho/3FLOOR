"""Stage 1: 10-step rollouts that save, at every inference call, the exact policy input (after the runner's pre-processors)
and the fixed noise used for that call, plus the action chunk the policy produced (reference).

    python collect_obs.py [--plan default]

Default plan: libero_spatial task 0-9 x init 0-1, libero_10 task 0,8,9 x init 0-4 (eager, 10 denoise steps,
n_action_steps 10, same runner pieces as src/run_rollouts.py). One work unit = one episode: GPU1 idleness is checked
(gpu_gate.wait_idle) before every episode. Resumable: finished episodes (obs/<suite>_t<task>_i<init>.pt) are skipped.
Noise for call c of an episode with seed s: torch.randn(1,50,32, generator=CPU Generator(seed = s*1000 + c)).
Images are stored as uint8 (exactly k/255 after pre-processing; checked per call), everything else as is.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import gpu_gate
import x2core as X
import run_rollouts as rr  # noqa: E402  (src/ is on sys.path via x2core)
from lerobot.utils.constants import ACTION

OBS = X.HERE / "obs"
PLAN = [("libero_spatial", t, i) for t in range(10) for i in range(2)] + [("libero_10", t, i) for t in (0, 8, 9) for i in range(5)]
SEED_BASE = {"libero_spatial": 1000, "libero_10": 5000}


def episode(policy, pre, post, env_pre, env_post, suite, task, init):
    seed = SEED_BASE[suite] + 100 * task + init
    env = rr.make_env(suite, task, init)
    max_steps = int(env.call("_max_episode_steps")[0])
    try:
        task_str = env.envs[0].task_description
    except Exception:  # noqa: BLE001
        task_str = ""
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy.reset()
    obs, info = env.reset(seed=[seed])
    calls, step, done, success, n_call = [], 0, False, False, 0
    t0 = time.perf_counter()
    while not done and step < max_steps:
        batch = rr.obs_to_batch(obs, env, pre, env_pre)
        if len(policy._action_queue) == 0:
            g = torch.Generator().manual_seed(seed * 1000 + n_call)
            noise = torch.randn(1, 50, 32, generator=g)
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(batch, noise=noise.to("cuda"))
            calls.append({"call": n_call, "env_step": step, "inputs": X.pack_batch(batch), "noise": noise,
                          "action_ref": chunk.float().cpu()})
            policy._action_queue.extend(chunk[:, : policy.config.n_action_steps].transpose(0, 1))
            n_call += 1
        action = policy._action_queue.popleft()
        action = post(action)
        action = env_post({ACTION: action})[ACTION]
        obs, reward, terminated, truncated, info = env.step(action.to("cpu").numpy())
        step += 1
        if "final_info" in info and isinstance(info["final_info"], dict):
            success = bool(np.asarray(info["final_info"]["is_success"])[0])
        elif "is_success" in info:
            success = bool(np.asarray(info["is_success"]).ravel()[0])
        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
    env.close()
    meta = {"suite": suite, "task": task, "init": init, "seed": seed, "success": success, "env_steps": step,
            "max_steps": max_steps, "n_calls": n_call, "rollout_s": time.perf_counter() - t0, "task_str": str(task_str)}
    return meta, calls


def write_index():
    calls = []
    for f in sorted(OBS.glob("*.pt")):
        d = torch.load(f, weights_only=False)
        mt = d["meta"]
        for j, c in enumerate(d["calls"]):
            calls.append({"file": f.name, "idx": j, "suite": mt["suite"], "task": mt["task"], "init": mt["init"],
                          "call": c["call"], "env_step": c["env_step"], "episode_success": mt["success"]})
    (OBS / "index.json").write_text(json.dumps({"n_calls": len(calls), "calls": calls}, indent=1))
    return len(calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="e.g. libero_spatial:0:0 for a 1-episode dry run")
    args = ap.parse_args()
    OBS.mkdir(exist_ok=True)
    plan = PLAN
    if args.only:
        s, t, i = args.only.split(":")
        plan = [(s, int(t), int(i))]
    todo = [p for p in plan if not (OBS / f"{p[0]}_t{p[1]}_i{p[2]}.pt").exists()]
    gpu_gate.status(f"stage1 collect: {len(todo)}/{len(plan)} episodes to go")
    if not todo:
        print("index:", write_index())
        return
    if not args.only:
        gpu_gate.wait_idle("stage1 collect (load)")
    X.set_determinism()
    policy, pre, post, env_pre, env_post = X.build_policy()
    X.set_plan(active=False)  # plain 10-step model (hooks inactive)
    for n, (suite, task, init) in enumerate(todo):
        st = gpu_gate.gpu_state() if args.only else gpu_gate.wait_idle(f"stage1 collect ep {n + 1}/{len(todo)}")
        meta, calls = episode(policy, pre, post, env_pre, env_post, suite, task, init)
        meta["gpu_state_before"] = st
        torch.save({"meta": meta, "calls": calls}, OBS / f"{suite}_t{task}_i{init}.pt")
        gpu_gate.status(f"stage1 collect ep {n + 1}/{len(todo)} {suite} t{task} i{init}: success={meta['success']} "
                        f"steps={meta['env_steps']} calls={meta['n_calls']} ({meta['rollout_s']:.0f}s)")
    print("index:", write_index())
    gpu_gate.status("stage1 collect: DONE")


if __name__ == "__main__":
    main()
