"""Stage 3: closed-loop success rate for one or more configs (eager unless --compile works, see compile_check.py).

    python rollout_eval.py configs_stage3/<name>.json [...]

Config JSON: {"name": ..., "steps": n}                 step reduction (S) / 10-step baseline (steps 10)
             {"name": ..., "plan": [[k, l, m], ...]}  fixed reuse map (U / A / M)
             {"name": ..., "delta": d}                online delta (D)
Episodes: libero_spatial task 0-9 x init 0-9 (100) + libero_10 task 0,8,9 x init 0-19 (60). Episode seed and per-call
noise are the same for every config (seed = base + 100*task + init, noise generator seed = seed*1000 + call), so the
configs are compared pairwise. One work unit = one config: GPU1 idleness is checked before each config (gpu_gate).
Resumable: results/stage3/<name>/episodes.jsonl. Failed episodes: the first 3 per config get a GIF (agentview, every
4th frame) and an action-trajectory summary.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np
import torch

import sys

import gpu_gate
import x2core as X
import run_rollouts as rr

sys.path.insert(0, str(X.HERE / "thor"))
import pi05_reuse_map as R  # noqa: E402
from lerobot.utils.constants import ACTION

OUT = X.HERE / "results/stage3"
EPISODES = [("libero_spatial", t, i) for t in range(10) for i in range(10)] + [("libero_10", t, i) for t in (0, 8, 9) for i in range(20)]
SEED_BASE = {"libero_spatial": 1000, "libero_10": 5000}


NOMINAL_REUSE = [0]  # cells reused per call when the compiled wrapper is used (no runtime counter there)


def cfg_to_map(cfg):
    mp = {}
    for k, l, m in cfg.get("plan", []):
        mp.setdefault(str(k), {}).setdefault(str(l), []).append(m)
    n = int(cfg.get("steps", 10))
    return {"num_steps": n, "map": mp, "guards": {"always_compute_steps": [0, n - 1], "max_consecutive_reuse": 2}}


def apply(policy, cfg, compile_mode=None):
    steps = int(cfg.get("steps", 10))
    policy.config.num_inference_steps = steps
    policy.model.config.num_inference_steps = steps
    R.remove_reuse_map(policy)
    NOMINAL_REUSE[0] = 0
    if compile_mode and "delta" not in cfg:  # fixed map / step count -> static compiled wrapper (thor/pi05_reuse_map.py)
        X.set_plan(active=False)
        rmap = cfg_to_map(cfg)
        R.validate(rmap)
        R.apply_reuse_map(policy, rmap, compile_mode=compile_mode)
        NOMINAL_REUSE[0] = len(cfg.get("plan", []))
        return compile_mode
    if "plan" in cfg:
        X.set_plan(plan=[tuple(c) for c in cfg["plan"]])
    elif "delta" in cfg:
        X.set_plan(delta={"attn": cfg["delta"], "mlp": cfg["delta"]})
    else:
        X.set_plan(active=False)
    return "eager"


def episode(policy, pre, post, env_pre, env_post, suite, task, init, keep_frames):
    seed = SEED_BASE[suite] + 100 * task + init
    env = rr.make_env(suite, task, init)
    max_steps = int(env.call("_max_episode_steps")[0])
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy.reset()
    obs, info = env.reset(seed=[seed])
    step, done, success, n_call, reused = 0, False, False, 0, 0
    frames, actions = [], []
    t0 = time.perf_counter()
    while not done and step < max_steps:
        if keep_frames and step % 4 == 0:
            frames.append(np.asarray(obs["pixels"]["image"][0])[::-1, ::-1].copy() if isinstance(obs.get("pixels"), dict) else None)
        batch = rr.obs_to_batch(obs, env, pre, env_pre)
        if len(policy._action_queue) == 0:
            g = torch.Generator().manual_seed(seed * 1000 + n_call)
            noise = torch.randn(1, 50, 32, generator=g)
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(batch, noise=noise.to("cuda"))
            reused += NOMINAL_REUSE[0] or int(sum(int(v.sum()) if torch.is_tensor(v) else int(v) for v in X.CTX.reuse_count.values()))
            policy._action_queue.extend(chunk[:, : policy.config.n_action_steps].transpose(0, 1))
            n_call += 1
        action = policy._action_queue.popleft()
        action = post(action)
        action = env_post({ACTION: action})[ACTION]
        a = action.to("cpu").numpy()
        actions.append(a[0].astype(np.float32))
        obs, reward, terminated, truncated, info = env.step(a)
        step += 1
        if "final_info" in info and isinstance(info["final_info"], dict):
            success = bool(np.asarray(info["final_info"]["is_success"])[0])
        elif "is_success" in info:
            success = bool(np.asarray(info["is_success"]).ravel()[0])
        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
    env.close()
    return {"suite": suite, "task": task, "init": init, "seed": seed, "success": success, "env_steps": step,
            "max_steps": max_steps, "n_calls": n_call, "reused_cells_total": reused,
            "rollout_s": time.perf_counter() - t0}, frames, np.stack(actions) if actions else np.zeros((0, 7))


def save_failure(d, rec, frames, actions):
    stem = f"{rec['suite']}_t{rec['task']}_i{rec['init']}"
    summ = {"episode": stem, "env_steps": rec["env_steps"], "n_calls": rec["n_calls"],
            "final_xyz_cumsum": actions[:, :3].sum(0).round(3).tolist() if len(actions) else None,
            "gripper_sign_changes": int((np.diff(np.sign(actions[:, 6])) != 0).sum()) if len(actions) else 0,
            "action_abs_mean": np.abs(actions).mean(0).round(3).tolist() if len(actions) else None}
    np.savez_compressed(d / f"fail_{stem}_actions.npz", actions=actions.astype(np.float16))
    fr = [f for f in frames if f is not None]
    if fr:
        try:
            import imageio
            from PIL import Image
            small = [np.asarray(Image.fromarray(f).resize((128, 128))) for f in fr]
            imageio.mimsave(d / f"fail_{stem}.gif", small, duration=0.12)
            summ["gif"] = f"fail_{stem}.gif"
        except Exception as e:  # noqa: BLE001
            summ["gif_error"] = str(e)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--only", default=None, help="suite:task:init for a dry run")
    ap.add_argument("--compile", default=None, help="torch.compile mode for step/plan configs (delta configs stay eager)")
    ap.add_argument("--episodes", default=None, help="replication set, e.g. libero_10:8:20-49 (suite:task:init range)")
    ap.add_argument("--out", default=None, help="output root (default results/stage3)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = X.HERE / args.out
    torch._dynamo.config.recompile_limit = 64
    cfgs = [json.loads(open(p).read()) for p in args.configs]
    episodes = EPISODES
    if args.only:
        s, t, i = args.only.split(":")
        episodes = [(s, int(t), int(i))]
    if args.episodes:
        s, t, r = args.episodes.split(":")
        lo, hi = (int(x) for x in r.split("-"))
        episodes = [(s, int(t), i) for i in range(lo, hi + 1)]
    policy = None
    for cfg in cfgs:
        use_c = args.compile if (args.compile and "delta" not in cfg) else None
        dname = cfg["name"] + ("__compile" if use_c else "")
        d = OUT / dname if not args.only else OUT / "dryrun" / dname
        d.mkdir(parents=True, exist_ok=True)
        f = d / "episodes.jsonl"
        done = set()
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                done.add((r["suite"], r["task"], r["init"]))
        todo = [e for e in episodes if e not in done]
        gpu_gate.status(f"stage3 {dname}: {len(todo)}/{len(episodes)} episodes to go")
        if not todo:
            continue
        st = gpu_gate.gpu_state() if args.only else gpu_gate.wait_idle(f"stage3 {dname}")
        if policy is None:
            X.set_determinism()
            policy, pre, post, env_pre, env_post = X.build_policy()
        mode = apply(policy, cfg, use_c)
        (d / "config.json").write_text(json.dumps({**cfg, "mode": mode, "gpu_state_at_start": st,
                                                   "saved_nominal": cfg["saved_nominal"] if "saved_nominal" in cfg else X.saved_fraction(cfg["plan"]) if "plan" in cfg else
                                                   (1 - cfg.get("steps", 10) / 10 if "steps" in cfg else None)}, indent=1))
        n_fail_saved = len(list(d.glob("fail_*.npz")))
        for n, (suite, task, init) in enumerate(todo):
            rec, frames, actions = episode(policy, pre, post, env_pre, env_post, suite, task, init, keep_frames=n_fail_saved < 3)
            rec.update({"config": cfg["name"], "finished": dt.datetime.now().isoformat(timespec="seconds")})
            if not rec["success"] and n_fail_saved < 3:
                rec["failure_summary"] = save_failure(d, rec, frames, actions)
                n_fail_saved += 1
            with open(f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            if (n + 1) % 20 == 0:
                gpu_gate.status(f"stage3 {dname}: {n + 1}/{len(todo)} episodes")
        gpu_gate.status(f"stage3 {dname}: DONE")
        X.set_plan(active=False)
        R.remove_reuse_map(policy)


if __name__ == "__main__":
    main()
