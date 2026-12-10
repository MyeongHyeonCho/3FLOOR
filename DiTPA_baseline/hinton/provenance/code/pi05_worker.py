"""exp5 (DiTPA S2 baseline), pi0.5-LIBERO worker. Started by pool.py (one process = one GPU slot); claims units from
<work>/units until none is left.

Unit kinds
  calib : one dense episode (Threshold calibration set: Spatial t0-9 + LIBERO-10 t0,8,9 x init 20,21). The dense
          10-step chunk drives the trajectory; for every call the offline driver (x2core) additionally
            - recomputes the dense chunk with all 36 x 10 branch outputs stored (must equal the rollout chunk),
            - cosine(out_{k-1}, out_k) for k = 1..9, every (layer, attn|mlp), FP32 over the whole (50 x 1024) output,
            - for k = 1..9: skips step k alone (all 36 cells reuse the last computed step = k-1) -> MSE vs dense
              (normalized action space, 50 x 7) and the sha256 of that chunk (used by check B).
          The policy inputs of the first 3 calls are stored (<work>/calls/<id>.pt) for check B.
  eval  : one episode per condition (episode-major: dense and every DiTPA map in the same process / GPU).
Episode seed / noise / caps as in the Threshold experiment: seed = base + 100*task + init (Spatial 1000, LIBERO-10
5000), per-call noise = randn((1,50,32), CPU generator seeded seed*1000+call), 10 actions executed per call,
cap = env max steps (Spatial 280, LIBERO-10 520). Eager (no torch.compile); latency is not measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EXP2 = HERE.parent / "exp2_module_reuse"
sys.path.insert(0, str(EXP2))
sys.path.insert(0, str(HERE))
import x2core as X  # noqa: E402
import run_rollouts as rr  # noqa: E402  (exp2 puts PROJECT/src on sys.path)
from lerobot.utils.constants import ACTION  # noqa: E402

import claims  # noqa: E402

SEED_BASE = {"libero_spatial": 1000, "libero_10": 5000}
CAP = {"libero_spatial": 280, "libero_10": 520}
STEPS = 10
CELLS_PER_STEP = [(l, m) for l in range(X.N_LAYERS) for m in X.MODULES]


def sha(a) -> str:
    if torch.is_tensor(a):
        a = a.detach().float().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def flat_arrays(obs, prefix=""):
    out = []
    if isinstance(obs, dict):
        for k in sorted(obs):
            out += flat_arrays(obs[k], f"{prefix}/{k}")
    elif isinstance(obs, np.ndarray) or torch.is_tensor(obs):
        out.append((prefix, np.asarray(obs)))
    return out


def obs_hashes(obs):
    arrs = flat_arrays(obs)
    state = hashlib.sha256(b"".join(a.tobytes() for k, a in arrs if "pixels" not in k)).hexdigest()
    full = hashlib.sha256(b"".join(a.tobytes() for _, a in arrs)).hexdigest()
    return state, full


def apply_condition(policy, cond, maps):
    if cond == "dense":
        X.set_plan(active=False)
    else:
        X.set_plan(plan=[tuple(c) for c in maps[cond]["plan"]])


def run_episode(policy, pre, post, env_pre, env_post, suite, task, init, cond, maps, on_call=None):
    seed = SEED_BASE[suite] + 100 * task + init
    env = rr.make_env(suite, task, init)
    max_steps = int(env.call("_max_episode_steps")[0])
    assert max_steps == CAP[suite], (max_steps, CAP[suite])
    apply_condition(policy, cond, maps)
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy.reset()
    obs, info = env.reset(seed=[seed])
    init_state, init_obs = obs_hashes(obs)
    trace = hashlib.sha256()
    first_action = None
    step, done, success, n_call = 0, False, False, 0
    reused = []
    t0 = time.perf_counter()
    call_obs, call_act = [], []  # per-call env observation / executed-action hashes (16 hex), to locate divergence
    while not done and step < max_steps:
        batch = rr.obs_to_batch(obs, env, pre, env_pre)
        if len(policy._action_queue) == 0:
            call_obs.append(obs_hashes(obs)[1][:16])
            g = torch.Generator().manual_seed(seed * 1000 + n_call)
            noise = torch.randn(1, 50, 32, generator=g)
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(batch, noise=noise.to("cuda"))
            reused.append(int(sum(int(v.sum()) if torch.is_tensor(v) else int(v) for v in X.CTX.reuse_count.values())))
            ex = chunk[:, : policy.config.n_action_steps]
            b = np.ascontiguousarray(ex.float().cpu().numpy()).tobytes()
            if first_action is None:
                first_action = hashlib.sha256(b).hexdigest()
            trace.update(b)
            call_act.append(hashlib.sha256(b).hexdigest()[:16])
            if on_call is not None:
                on_call(n_call, step, batch, noise, chunk)
                apply_condition(policy, cond, maps)
            policy._action_queue.extend(ex.transpose(0, 1))
            n_call += 1
        action = policy._action_queue.popleft()
        action = post(action)
        action = env_post({ACTION: action})[ACTION]
        a = action.to("cpu").numpy()
        obs, reward, terminated, truncated, info = env.step(a)
        step += 1
        if "final_info" in info and isinstance(info["final_info"], dict):
            success = bool(np.asarray(info["final_info"]["is_success"])[0])
        elif "is_success" in info:
            success = bool(np.asarray(info["is_success"]).ravel()[0])
        done = bool(np.asarray(terminated)[0] or np.asarray(truncated)[0])
    env.close()
    return {"suite": suite, "task": task, "init": init, "seed": seed, "cap": max_steps, "condition": cond,
            "success": success, "env_steps": step, "calls": n_call, "reused_cells_per_call": sorted(set(reused)),
            "action_trace_sha256": trace.hexdigest(), "first_action_sha256": first_action,
            "initial_state": init_state, "initial_observation": init_obs, "rollout_s": round(time.perf_counter() - t0, 2),
            "call_obs_sha16": call_obs, "call_action_sha16": call_act}


class CalibAnalysis:
    """Per-call cosine + single-step-skip MSE (see module docstring)."""

    def __init__(self, policy):
        self.policy = policy
        self.calls = []
        self.packed = []

    @torch.inference_mode()
    def __call__(self, n_call, env_step, batch, noise, chunk):
        pol = self.policy
        ps = X.prefix_state(pol, batch)
        store = {}
        X.set_plan(plan=(), store=store)
        dense = X.chunk_from_x(X.denoise(pol, ps, noise.cuda().clone(), 0, STEPS))
        driver_equal = bool(torch.equal(dense, chunk.float()))
        cos = np.zeros((STEPS - 1, X.N_LAYERS, len(X.MODULES)), np.float64)
        for k in range(1, STEPS):
            for l in range(X.N_LAYERS):
                for mi, m in enumerate(X.MODULES):
                    a = store[(k - 1, l, m)].float().flatten()
                    b = store[(k, l, m)].float().flatten()
                    cos[k - 1, l, mi] = float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))
        store.clear()
        mse, skip_sha, nreuse = [], [], []
        for k in range(1, STEPS):
            X.set_plan(plan=[(k, l, m) for l, m in CELLS_PER_STEP])
            c = X.chunk_from_x(X.denoise(pol, ps, noise.cuda().clone(), 0, STEPS))
            nreuse.append(int(sum(int(v) for v in X.CTX.reuse_count.values())))
            mse.append(float(X.mse(c, dense)[0]))
            skip_sha.append(sha(c))
        X.set_plan(active=False)
        assert all(n == len(CELLS_PER_STEP) for n in nreuse), nreuse
        self.calls.append({"call": n_call, "env_step": env_step, "driver_equal": driver_equal, "dense_sha": sha(dense),
                           "cos": np.round(cos, 7).tolist(), "mse_skip": mse, "skip_sha": skip_sha})
        if n_call < 3:  # inputs of the first 3 calls per episode (check B)
            self.packed.append({"call": n_call, "env_step": env_step, "inputs": X.pack_batch(batch), "noise": noise.clone()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--maps", type=Path, default=HERE / "maps")
    ap.add_argument("--max-units", type=int, default=10**9)
    a = ap.parse_args()
    work = a.work.resolve()
    X.set_determinism()
    torch._dynamo.config.recompile_limit = 64
    adm = claims.gpu_admission(float(os.environ.get("EXP5_NEED_GIB", os.environ.get("EXP2_MEM_CAP_GIB", 10))))
    policy, pre, post, env_pre, env_post = X.build_policy()
    claims.admission_done(adm)
    gpu = {"gpu": torch.cuda.get_device_name(0), "gpu_index": os.environ.get("EXP5_GPU"),
           "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid), "hostname": socket.gethostname(),
           "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "pid": os.getpid(),
           "mode": "eager", "mem_cap_gib": os.environ.get("EXP2_MEM_CAP_GIB")}
    maps = {}
    for f in sorted(a.maps.glob("ditpa_d*.json")) if a.maps.exists() else []:
        maps[f.stem] = json.loads(f.read_text())
    n_done = 0
    while n_done < a.max_units:
        got = claims.claim_next(work)
        if got is None:
            break
        uid, spec = got
        suite, task, init = spec["suite"], spec["task"], spec["init"]
        print(f"[{time.strftime('%H:%M:%S')}] {uid} {spec}", flush=True)
        if spec["kind"] == "calib":
            ana = CalibAnalysis(policy)
            rec = run_episode(policy, pre, post, env_pre, env_post, suite, task, init, "dense", maps, on_call=ana)
            rec.update(gpu, id=uid, kind="calib", calls_detail=ana.calls,
                       finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
            (work / "out").mkdir(exist_ok=True)
            (work / "calls").mkdir(exist_ok=True)
            torch.save({"id": uid, "spec": spec, "calls": ana.packed}, work / "calls" / f"{uid}.pt")
            (work / "out" / f"{uid}.json").write_text(json.dumps(rec))
        else:
            for cond in spec["conditions"]:
                f = work / "out" / cond / f"{uid}.json"
                if f.exists():
                    continue
                if cond != "dense" and cond not in maps:
                    raise SystemExit(f"map for {cond} missing in {a.maps}")
                rec = run_episode(policy, pre, post, env_pre, env_post, suite, task, init, cond, maps)
                if cond != "dense":
                    rec["map_sha256"] = hashlib.sha256((a.maps / f"{cond}.json").read_bytes()).hexdigest()
                    exp = len(maps[cond]["plan"])
                    assert rec["reused_cells_per_call"] == [exp], (rec["reused_cells_per_call"], exp)
                rec.update(gpu, id=uid, kind="eval", finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(rec, indent=1))
                print(f"  {cond}: success={rec['success']} steps={rec['env_steps']} calls={rec['calls']}", flush=True)
        claims.finish(work, uid)
        n_done += 1
    X.set_plan(active=False)


if __name__ == "__main__":
    main()
