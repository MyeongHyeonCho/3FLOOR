"""exp5 (DiTPA S2 baseline) worker for gr00t-libero, gr00t-robocasa and xiaomi-robocasa, built on the teammate's
Threshold runner (TH_PROJECT/runner.py: same jobs, seeds, caps, simulator workers, reuse controllers and episode
loops; imported, not modified). Started by pool.py through run_th_worker.sh; claims units from <work>/units.

  calib unit : one dense profile episode (Threshold profile set: LIBERO init 20/21, Kitchen-24 seeds 100/101). For
               every policy call: FP32 cosine(out_{k-1}, out_k) of every (layer, attn|mlp) branch output, and for each
               k = 1..n-1 the same call re-run with step k skipped (every branch of step k reuses step k-1) -> MSE vs
               the dense actions (action values returned by the policy, concatenated) and their sha256. The first call
               of every episode is also re-run dense to check run-to-run bit-exactness.
  eval unit  : one episode per condition (dense + DiTPA maps), same process / GPU (episode-major).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import claims  # noqa: E402

E = Path(os.environ["TH_PROJECT"]).resolve()
_spec = importlib.util.spec_from_file_location("th_runner", E / "runner.py")
TR = importlib.util.module_from_spec(_spec)
sys.modules["th_runner"] = TR
_spec.loader.exec_module(TR)
BR = TR.BRANCHES


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def flat_actions(pred) -> np.ndarray:
    if isinstance(pred, dict):
        return np.concatenate([np.asarray(pred[k], np.float64).reshape(-1) for k in sorted(pred)])
    return np.asarray(pred, np.float64).reshape(-1)


def action_bytes(pred) -> bytes:
    if isinstance(pred, dict):
        return b"".join(np.ascontiguousarray(np.asarray(pred[k])).tobytes() for k in sorted(pred))
    return np.ascontiguousarray(np.asarray(pred)).tobytes()


def cos_table(hist, n, L, torch):
    """hist[(l, b)] = [output at step 0..n-1] -> (n-1, L, 2) FP32 cosine of consecutive steps."""
    out = np.zeros((n - 1, L, 2))
    for (l, b), outs in hist.items():
        if len(outs) != n:
            raise ValueError(f"expected {n} outputs for {(l, b)}, got {len(outs)}")
        flat = torch.stack([o.detach() for o in outs]).flatten(1).float()
        unit = flat / torch.linalg.vector_norm(flat, dim=1).clamp_min(1e-12)[:, None]
        out[:, l, BR.index(b)] = (unit[:-1] * unit[1:]).sum(1).clamp(-1, 1).cpu().numpy()
    return out


class Calls:
    """Per-episode call bookkeeping: action trace hash + calibration rows."""

    def __init__(self):
        self.trace = hashlib.sha256()
        self.first = None
        self.rows = []
        self.n = 0

    def add_actions(self, pred):
        b = action_bytes(pred)
        if self.first is None:
            self.first = sha_bytes(b)
        self.trace.update(b)
        self.n += 1


# ---------------------------------------------------------------------------------------------------------- GR00T
class Groot:
    def __init__(self, pair, stack, env, torch):
        self.pair, self.torch = pair, torch
        self.n, self.L, _ = TR.SPECS[pair]
        from reuse import ReuseController
        if pair.endswith("-libero"):
            from execution import make_policy, obs_for_policy, actions_to_env
            self.obs_for_policy, self.actions_to_env = obs_for_policy, actions_to_env
            env["PYTHONPATH"] = f"{TR.G}/cache/sim-overlay:{TR.G}"
            self.conn = TR.pipe_worker(stack, [env["SIM_PYTHON"], str(TR.G / "simulation.py")], env)
            self.policy, self.ctrl = make_policy("libero_spatial")
        else:
            sys.path.insert(0, str(TR.G))
            from gr00t.data.embodiment_tags import EmbodimentTag
            from gr00t.policy.gr00t_policy import Gr00tPolicy
            self.rc = TR.load_module("groot_kitchen_runner", TR.R / "run.py")
            env["PYTHONPATH"] = ":".join(map(str, (
                TR.R / "cache/sim-overlay", TR.X / "sim-overlay",
                TR.R / "upstream/external_dependencies/robocasa", TR.X / "robosuite-src")))
            sim_lib = Path(env["TH_ROBO_PY"]).parent.parent / "lib"
            env["LD_LIBRARY_PATH"] = f"{sim_lib}:{env.get('LD_LIBRARY_PATH', '')}"
            self.conn = TR.pipe_worker(stack, [env["TH_ROBO_PY"], str(TR.R / "sim_worker.py"), "--fd"], env)
            self.policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON, str(self.rc.MODELDIR), device="cuda:0")
            self.ctrl = ReuseController(self.policy.model.action_head)
        if self.ctrl.head.num_inference_timesteps != self.n:
            raise ValueError("GR00T checkpoint default denoising steps differ")
        self.modules = [(i, b, m) for i, blk in enumerate(self.ctrl.blocks) for b, m in (("attn", blk.attn1), ("mlp", blk.ff))]
        if len(self.modules) != 2 * self.L:
            raise ValueError("unexpected number of DiT layers")
        self.hist = None
        for l, b, m in self.modules:
            m.register_forward_hook(self._hook((l, b)))
        self.orig_get_action = self.policy.get_action

    def _hook(self, key):
        def f(mod, args, out):
            if self.hist is not None:
                self.hist[key].append(out.detach().clone())
        return f

    def _call(self, obs):
        return self.orig_get_action(copy.deepcopy(obs))

    def wrapped_get_action(self, calls: Calls, plan, calib):
        torch = self.torch

        def get_action(obs):
            seed = self.ctrl.head.paired_noise_seed
            if calib:
                self.hist = {(l, b): [] for l, b, _ in self.modules}
            try:
                res = self._call(obs)
            finally:
                hist, self.hist = self.hist, None
            reused = self.ctrl.reused
            calls.add_actions(res[0])
            if calib:
                dense = flat_actions(res[0])
                row = {"call": calls.n - 1, "cos": np.round(cos_table(hist, self.n, self.L, torch), 7).tolist()}
                del hist
                if calls.n == 1:
                    self.ctrl.begin(seed)
                    row["repeat_equal"] = bool(np.array_equal(flat_actions(self._call(obs)[0]), dense))
                mse, shas = [], []
                for k in range(1, self.n):
                    self.ctrl.configure(self.n, [(k, l, b) for l, b, _ in self.modules])
                    self.ctrl.begin(seed)
                    r = self._call(obs)
                    if self.ctrl.reused != 2 * self.L:
                        raise ValueError("skip-step reuse count differs")
                    mse.append(float(np.mean((flat_actions(r[0]) - dense) ** 2)))
                    shas.append(sha_bytes(action_bytes(r[0])))
                self.ctrl.configure(self.n, plan)
                self.ctrl.begin(seed)
                self.ctrl.reused = reused
                row.update(mse_skip=mse, skip_sha=shas)
                calls.rows.append(row)
            return res
        return get_action

    def episode(self, job, cond, plan, calib):
        calls = Calls()
        self.ctrl.configure(self.n, plan)
        ga = self.wrapped_get_action(calls, plan, calib)
        with patch.object(self.policy, "get_action", ga):
            if self.pair.endswith("-libero"):
                def predict(raw, seed):
                    self.ctrl.begin(seed)
                    action, _ = self.policy.get_action(self.obs_for_policy(raw, self.policy))
                    if self.ctrl.reused != len(plan):
                        raise ValueError("GR00T reused branch count differs")
                    return self.actions_to_env(action)
                row = TR.libero_inference(self.conn, job, predict, self.policy.reset, self.torch)
            else:
                cfg = dict(steps=self.n, plan=plan)
                r = self.rc.run_episode(self.conn, self.policy, self.ctrl, cond, cfg, job["task"], job["seed"], Lock())
                row = dict(success=r["success"], steps=r["env_steps"], calls=r["calls"], latency_ms=r["query_wall_ms"],
                           initial_state=r["initial_state_sha256"], initial_observation=r["initial_rgb_sha256"],
                           instruction=r["instruction"])
        return row, calls


# --------------------------------------------------------------------------------------------------------- Xiaomi
class Xiaomi:
    def __init__(self, pair, stack, env, torch):
        self.pair, self.torch = pair, torch
        self.n, self.L, _ = TR.SPECS[pair]
        sys.path.insert(0, str(TR.X))
        from run_server import load_model, to_device
        from action_reuse import ActionReuse
        self.to_device = to_device
        torch.set_float32_matmul_precision("highest")
        self.model = load_model()
        self.engine = ActionReuse(self.model)
        if len(self.engine.branches) != 2 * self.L:
            raise ValueError("unexpected number of Xiaomi DiT layers")
        # sim-overlay-xr (Hinton addition): torch 2.8.0+cpu / transformers 4.57.1 / tyro for the xr sim worker; the
        # teammate's H100 sim interpreter had these in its base environment.
        env["PYTHONPATH"] = ":".join(map(str, (TR.X / "sim-overlay", TR.X / "sim-source", TR.X / "robosuite-src",
                                               TR.X / "sim-overlay-xr")))
        sim_lib = Path(env["TH_ROBO_PY"]).parent.parent / "lib"
        env["LD_LIBRARY_PATH"] = f"{sim_lib}:{env.get('LD_LIBRARY_PATH', '')}"
        self.conn = TR.pipe_worker(stack, [env["TH_ROBO_PY"], str(E / "runner.py"), "xr-worker"], env)

    def _run(self, inp, cells, capture=False):
        n, eng = self.n, self.engine
        if capture:
            with eng.activate("capture", {}):
                out = self.model(**inp, num_steps=n).actions
                if eng.step != n - 1:
                    raise ValueError("Xiaomi denoising-step count differs")
                hist = {(l, b): [eng.last[(k, 2 * l + BR.index(b))] for k in range(n)]
                        for l in range(self.L) for b in BR}
                cos = cos_table(hist, n, self.L, self.torch)
            return out, cos
        with eng.activate("reuse", cells) if cells else nullcontext():
            out = self.model(**inp, num_steps=n).actions
            if cells and eng.step != n - 1:
                raise ValueError("Xiaomi denoising-step count differs")
        return out, None

    def episode(self, job, cond, plan, calib):
        torch, n = self.torch, self.n
        cells = {(k, 2 * l + int(b == "mlp")) for k, l, b in plan}
        calls = Calls()
        self.conn.send(job)
        while True:
            variant, arrays = TR.recv(self.conn)
            if variant == "episode":
                r = arrays
                row = dict(success=bool(r["success"]), steps=r["steps"], calls=r["calls"], latency_ms=r["inference_ms"],
                           initial_state=r["initial_state_sha256"], initial_observation=r["initial_rgb_state_sha256"],
                           instruction=r["instruction"])
                return row, calls
            if variant != "native5" or arrays["seed"] != 42:
                raise ValueError("Unexpected Xiaomi policy request")
            inp = self.to_device(arrays, self.model)
            out, cos = self._run(inp, cells, capture=calib)
            out = out.float().cpu().numpy()
            torch.cuda.synchronize()
            calls.add_actions(out)
            if calib:
                row = {"call": calls.n - 1, "cos": np.round(cos, 7).tolist()}
                if calls.n == 1:
                    row["repeat_equal"] = bool(np.array_equal(self._run(inp, set())[0].float().cpu().numpy(), out))
                mse, shas = [], []
                for k in range(1, n):
                    o, _ = self._run(inp, {(k, j) for j in range(2 * self.L)})
                    o = o.float().cpu().numpy()
                    mse.append(float(np.mean((o.astype(np.float64) - out.astype(np.float64)) ** 2)))
                    shas.append(sha_bytes(np.ascontiguousarray(o).tobytes()))
                row.update(mse_skip=mse, skip_sha=shas)
                calls.rows.append(row)
            self.conn.send(((out.shape, out.tobytes()), 0.0))


# ----------------------------------------------------------------------------------------------------------- main
def load_maps(maps_dir: Path, pair):
    out = {}
    if maps_dir.exists():
        for f in sorted(maps_dir.glob("ditpa_d*.json")):
            obj = json.loads(f.read_text())
            n, L, _ = TR.SPECS[pair]
            if (obj["pair"], obj["steps"], obj["layers"]) != (pair, n, L):
                raise ValueError(f"map identity mismatch: {f}")
            out[f.stem] = ([tuple(c) for c in obj["plan"]], TR.digest(f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", required=True, choices=("gr00t-libero", "gr00t-robocasa", "xiaomi-robocasa"))
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--maps", type=Path, default=None)
    ap.add_argument("--make-units", choices=("calib", "eval", "conf"), default=None)
    ap.add_argument("--conditions", nargs="*", default=["dense"])
    a = ap.parse_args()
    if a.make_units:
        prof = a.make_units == "calib"
        js = list(TR.jobs(a.pair, prof))
        if not prof:  # longest horizons first so that the tail of the run is short
            js.sort(key=lambda j: -j["cap"])
        if a.make_units == "conf":  # serial-vs-parallel conformance: 3 evaluation episodes
            js = [js[0], js[len(js) // 2], js[-1]]
        specs = {(j["id"] if prof else f"{n:03d}_{j['id']}"):
                 ({"kind": "calib", "job": j} if prof else {"kind": "eval", "job": j, "conditions": a.conditions})
                 for n, j in enumerate(js)}
        claims.write_units(a.work.resolve(), specs)
        print(len(specs), "units in", a.work)
        return
    import torch
    cap = os.environ.get("EXP5_MEM_CAP_GIB")
    if cap:
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, float(cap) * 2**30 / torch.cuda.get_device_properties(0).total_memory), 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    work = a.work.resolve()
    maps = load_maps(a.maps or HERE / "maps" / a.pair, a.pair)
    meta = {"gpu": torch.cuda.get_device_name(0), "gpu_index": os.environ.get("EXP5_GPU"),
            "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid), "hostname": socket.gethostname(),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "pid": os.getpid(),
            "mode": "eager", "mem_cap_gib": cap}
    with ExitStack() as stack, torch.inference_mode():
        env = dict(os.environ)
        adm = claims.gpu_admission(float(os.environ.get("EXP5_NEED_GIB", cap or 10)))
        agent = (Xiaomi if a.pair.startswith("xiaomi") else Groot)(a.pair, stack, env, torch)
        claims.admission_done(adm)
        n = agent.n
        while True:
            got = claims.claim_next(work)
            if got is None:
                break
            uid, spec = got
            job = spec["job"]
            print(f"[{time.strftime('%H:%M:%S')}] {uid}", flush=True)
            if spec["kind"] == "calib":
                row, calls = agent.episode(job, "dense-profile", [], True)
                if len(calls.rows) != row["calls"]:
                    raise ValueError("calibration rows do not match the episode's calls")
                row.update(meta, job=job, id=uid, kind="calib", condition="dense-profile", steps_native=n,
                           action_trace_sha256=calls.trace.hexdigest(), first_action_sha256=calls.first,
                           calls_detail=calls.rows, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
                row.pop("latency_ms", None)
                TR.save(work / "out" / f"{uid}.json", row)
            else:
                for cond in spec["conditions"]:
                    f = work / "out" / cond / f"{uid}.json"
                    if f.exists():
                        continue
                    plan, map_sha = ([], None) if cond == "dense" else maps[cond]
                    row, calls = agent.episode(job, cond, plan, False)
                    row.pop("latency_ms", None)
                    row.update(meta, job=job, id=uid, kind="eval", condition=cond, steps_native=n, map_sha256=map_sha,
                               reused_cells_per_call=len(plan), action_trace_sha256=calls.trace.hexdigest(),
                               first_action_sha256=calls.first, finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
                    TR.save(f, row)
                    print(f"  {cond}: success={row['success']} steps={row['steps']} calls={row['calls']}", flush=True)
            claims.finish(work, uid)


if __name__ == "__main__":
    main()
