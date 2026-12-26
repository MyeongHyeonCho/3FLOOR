from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import csv
import fcntl
import hashlib
import importlib.util
from itertools import combinations, product
import json
import math
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from threading import Lock
from unittest.mock import patch

import numpy as np

E = Path(os.environ["TH_PROJECT"]).resolve()
G = E / "groot/n16"
R = E / "groot16-robocasa"
X = E / "xiaomi"
P = E / "cosine-pilot/pi05-libero"
sys.path.insert(0, str(E))

TH_G = ("0.98", "0.96", "0.94")
TH_G_EXT = ('0.98', '0.96', '0.94', '0.92', '0.90', '0.88', '0.86', '0.84', '0.82', '0.80', '0.78')
TH_X = ("0.96", "0.94", "0.92", "0.90", "0.88")
SPECS = {
    "pi-libero": (10, 18, TH_G_EXT),
    "gr00t-libero": (4, 32, TH_G_EXT),
}
LIB = {"libero_spatial": (range(10), 1000, 280),
       "libero_10": ((0, 8, 9), 5000, 520)}
KITCHEN = json.loads((E/"robocasa24.json").read_text())["task_horizons_Xiaomi"]
BRANCHES = ("attn", "mlp")


def jobs(pair, profile):
    if pair.endswith("-libero"):
        for suite, (tasks, base, cap) in LIB.items():
            for task, init in product(tasks, (20, 21) if profile else (0,)):
                yield dict(id=f"{suite}_t{task:02d}_i{init:02d}", suite=suite,
                           task=task, init=init, seed=base+100*task+init, cap=cap)
    else:
        for task, cap in KITCHEN.items():
            for seed in ((100, 101) if profile else range(10)):
                yield dict(id=f"{task}_s{seed:03d}", task=task, seed=seed, cap=cap)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_metadata(torch):
    device = torch.cuda.get_device_properties(0)
    uuid = getattr(device, "uuid", None)
    if not uuid:
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True, timeout=10,
        ).strip()
        if not uuid.startswith("GPU-") or len(uuid.splitlines()) != 1:
            raise RuntimeError(f"Cannot identify the Thor CUDA device: {uuid!r}")
        uuid = uuid.removeprefix("GPU-")
    return dict(gpu=device.name, gpu_uuid=str(uuid), hostname=platform.node(),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fit(pair, work):
    n, layers, thresholds = SPECS[pair]
    keys = [(layer, b, j, k)
            for layer, b in product(range(layers), BRANCHES)
            for j, k in combinations(range(n), 2)]
    columns = {key: col for col, key in enumerate(keys)}
    per_episode, weights, sources = [], [], []
    planned = list(jobs(pair, True))
    for job in planned:
        base = work/"profile"/job["id"]
        rec = read(base/"episode.json")
        if rec["job"] != job or rec["condition"] != "dense-profile" or rec["steps"] != n:
            raise ValueError(f"Wrong profile metadata at {base}")
        calls = rec["calls"]
        values = np.full((calls, len(keys)), np.nan, dtype=np.float32)
        seen = np.zeros_like(values, dtype=bool)
        with (base/"samples.csv").open() as f:
            for r in csv.DictReader(f):
                call = int(r["call"])
                key = int(r["layer"]), r["branch"], int(r["ref_step"]), int(r["step"])
                col = columns[key]
                val = float(r["cosine"])
                if not 0 <= call < calls or seen[call, col] or math.isinf(val) or abs(val) > 1:
                    raise ValueError(f"Invalid or duplicate profile sample in {base}: {r}")
                seen[call, col] = True
                values[call, col] = val
        if calls < 1 or not seen.all():
            raise ValueError(f"Incomplete episode {base}")
        per_episode.append(values)
        weights.extend([1/(len(planned)*calls)]*calls)
        sources.append({"episode":job["id"], "calls":calls, "csv_sha256":digest(base/"samples.csv")})
    values = np.concatenate(per_episode)
    weights = np.asarray(weights, dtype=np.float64)
    q10 = {}
    for key, col in columns.items():
        sample = values[:, col]
        if not np.isfinite(sample).all():
            q10[key] = None
            continue
        order = np.argsort(sample, kind="stable")
        index = np.searchsorted(np.cumsum(weights[order]), .10-1e-12, side="left")
        q10[key] = float(sample[order[index]])
    for th in thresholds:
        plan, cells = [], []
        for layer, b in product(range(layers), BRANCHES):
            last = 0
            for k in range(n):
                source = last if k else None
                score = q10[(layer, b, last, k)] if k else None
                reuse = score is not None and score >= float(th)
                if reuse:
                    plan.append([k, layer, b])
                else:
                    last = k
                cells.append(dict(step=k, layer=layer, branch=b, reuse=reuse,
                                  compared_step=source, source_step=last, q10=score))
        save(work/"maps"/f"th{th}.json", dict(
            pair=pair, threshold=th, steps=n, layers=layers, plan=sorted(plan),
            always_compute_steps=[0], max_consecutive_reuse=None,
            rule="weighted empirical P10, equal episode weight, versus last computed step",
            profile_episodes=sources, cells=cells,
        ))
        print(pair, th, len(plan), "/", n*layers*2, flush=True)


def static_map(pair, work, condition):
    if condition == "dense":
        return [], None
    n, layers, thresholds = SPECS[pair]
    path = work/"maps"/f"{condition}.json"
    obj = read(path)
    if (condition not in {f"th{t}" for t in thresholds}
            or (obj["pair"], obj["steps"], obj["layers"]) != (pair, n, layers)):
        raise ValueError(f"Map identity mismatch: {path}")
    plan = [tuple(cell) for cell in obj["plan"]]
    if len(set(plan)) != len(plan) or any(
        not (0 < k < n and 0 <= l < layers and b in BRANCHES) for k,l,b in plan
    ):
        raise ValueError(f"Invalid reuse cell in {path}")
    return plan, digest(path)


def pipe_worker(stack, cmd, env):
    conn, child = Pipe()
    try:
        proc = subprocess.Popen(cmd + [str(child.fileno())], env=env,
                                pass_fds=[child.fileno()])
    finally:
        child.close()

    def close():
        try:
            conn.send(None)
        except (OSError, EOFError):
            pass
        conn.close()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=15)

    stack.callback(close)
    return conn


def recv(conn):
    msg = conn.recv()
    if isinstance(msg, dict) and "error" in msg:
        raise RuntimeError(msg["error"])
    return msg


def xr_worker(fd):
    from transformers import AutoProcessor
    sys.path.insert(0, str(X))
    import run_sim as sim
    proc = AutoProcessor.from_pretrained(str(X/"ckpt"), trust_remote_code=True, use_fast=False)

    class Policy(sim.xr.EvalClient):
        def __call__(self, *args, **kwargs):
            t = time.perf_counter()
            out = super().__call__(*args, **kwargs)
            self.client.last_latency = (time.perf_counter()-t)*1000
            return out

    if dict(sim.xr.TASK_MAX_STEPS) != KITCHEN:
        raise ValueError("Xiaomi task/horizon manifest differs from RoboCasa 24")
    with Connection(fd) as conn:
        policy = Policy.__new__(Policy)
        policy.processor = proc
        policy.client = sim.LocalClient(proc, conn)
        while True:
            job = conn.recv()
            if job is None:
                break
            policy.client.variant = "native5"
            result = sim.episode(job["task"], job["seed"], "native5", policy, X)
            conn.send(("episode", result))


def xr_inference(conn, model, engine, job, plan, measure, n):
    from run_server import to_device
    import torch
    native_cells = {(k, 2*l+int(b == "mlp")) for k,l,b in plan}

    def predict(inputs):
        with engine.activate("reuse", native_cells) if native_cells else nullcontext():
            result = model(**inputs, num_steps=n).actions
            if native_cells and engine.step != n-1:
                raise ValueError("Xiaomi denoising-step count differs")
        return result

    run = measure(predict)
    conn.send(job)
    while True:
        variant, arrays = recv(conn)
        if variant == "episode":
            row = arrays
            return dict(success=bool(row["success"]), steps=row["steps"], calls=row["calls"],
                        latency_ms=row["inference_ms"], initial_state=row["initial_state_sha256"],
                        initial_observation=row["initial_rgb_state_sha256"], instruction=row["instruction"])
        if variant != "native5" or arrays["seed"] != 42:
            raise ValueError("Unexpected Xiaomi policy request")
        inp = to_device(arrays, model)
        out = run(inp).float().cpu().numpy()
        torch.cuda.synchronize()
        conn.send(((out.shape, out.tobytes()), 0.0))


def libero_inference(conn, job, predict, reset, torch, snapshot=None):
    reset()
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    conn.send((job["suite"], job["task"], job["init"], job["seed"], False))
    times, first, raw_hash, instruction = [], None, None, None
    trajectory = hashlib.sha256()
    first_action = None
    while True:
        raw, step, horizon, done, success, _ = recv(conn)
        if horizon != job["cap"]:
            raise ValueError("LIBERO horizon differs from manifest")
        if done:
            break
        if not times:
            for camera in ("image", "wrist"):
                if raw[camera].shape != (256, 256, 3):
                    raise ValueError(f"Invalid LIBERO {camera} camera shape: {raw[camera].shape}")
            state = ("pos", "quat", "gripper")
            first = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in state)).hexdigest()
            raw_hash = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in (*state,"image","wrist"))).hexdigest()
            instruction = str(raw["prompt"])
            if snapshot is not None:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                temp = snapshot.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, **raw, noise_seed=np.int64(job["seed"]*1000))
                temp.replace(snapshot)
        torch.cuda.synchronize()
        start = time.perf_counter()
        actions = predict(raw, job["seed"]*1000+len(times))
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid LIBERO action for {job['id']}: {actions.shape}")
        action_bytes = np.ascontiguousarray(actions).tobytes()
        if len(times) == 1:
            first_action = hashlib.sha256(action_bytes).hexdigest()
        trajectory.update(action_bytes)
        conn.send(actions)
    return dict(success=bool(success), steps=step, calls=len(times), latency_ms=times,
                action_trace_sha256=trajectory.hexdigest(), first_action_sha256=first_action,
                initial_state=first, initial_observation=raw_hash, instruction=instruction)


def run(pair, work, profile, conditions, limit, shard, only):
    import torch
    from cosine_pilot import BranchCosineRecorder

    n, layers, _ = SPECS[pair]
    condition = None
    plan = []
    selected = [job for job in jobs(pair, profile) if not only or job["id"] in only]
    if only and {job["id"] for job in selected} != set(only):
        raise ValueError("Unknown explicit episode ID")
    selected = selected[shard[0]::shard[1]][:limit]

    def snapshot(job):
        if condition=="dense" and pair.endswith("-libero"):
            return work/"latency_inputs"/f"{job['id']}.npz"
        return None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    runtime = runtime_metadata(torch)
    with ExitStack() as stack, torch.inference_mode():
        env = dict(os.environ)
        warmup_calls = 3
        if pair.endswith("-robocasa"):
            sim_lib = Path(env["TH_ROBO_PY"]).parent.parent / "lib"
            env["LD_LIBRARY_PATH"] = f"{sim_lib}:{env.get('LD_LIBRARY_PATH','')}"
        if pair.endswith("-libero"):
            env["PYTHONPATH"] = f"{G}/cache/sim-overlay:{G}"
            conn = pipe_worker(stack, [env["SIM_PYTHON"], str(G/"simulation.py")], env)
        if pair == "pi-libero":
            pi = load_module("pi05_pilot_adapter", P/"run.py")
            torch.set_float32_matmul_precision("highest")
            policy, pre, post, env_pre, env_post, _ = pi.init_policy()
            blocks = policy.model.paligemma_with_expert.gemma_expert.model.layers
            modules = [(i,b,m) for i,block in enumerate(blocks)
                       for b,m in (("attn",block.self_attn.o_proj),("mlp",block.mlp))]
            if not profile:
                import pi05_reuse_map as reuse

            def select_condition():
                if profile:
                    return None
                nested = {}
                for k,l,b in plan:
                    nested.setdefault(str(k),{}).setdefault(str(l),[]).append(b)
                map_obj = dict(num_steps=n, map=nested, guards=dict(
                    always_compute_steps=[0], max_consecutive_reuse=None))
                reuse.validate(map_obj)
                reuse.apply_reuse_map(policy, map_obj, compile_mode=None, exact_opts=None)
                return map_obj
            checked_pi = False

            def conduct(job, measure):
                predict_chunk = measure(policy.predict_action_chunk)

                def predict(raw, seed):
                    nonlocal checked_pi
                    noise = torch.randn((1,50,32), generator=torch.Generator().manual_seed(seed)).cuda()
                    batch = pi.get_inputs(raw, env_pre, pre)
                    if not profile and not checked_pi:
                        reuse.remove_reuse_map(policy)
                        stock = policy.predict_action_chunk(batch, noise=noise)
                        empty = dict(map_obj, map={})
                        reuse.apply_reuse_map(policy, empty, compile_mode=None, exact_opts=None)
                        dense = policy.predict_action_chunk(batch, noise=noise)
                        if not torch.equal(stock, dense):
                            raise ValueError("pi0.5 empty wrapper differs from stock on paired input")
                        reuse.apply_reuse_map(policy, map_obj, compile_mode=None, exact_opts=None)
                        checked_pi = True
                    chunk = predict_chunk(batch, noise=noise)
                    if chunk.shape != (1,50,7) or not torch.isfinite(chunk).all():
                        raise ValueError("Invalid pi0.5 action chunk")
                    return torch.stack([env_post({"action":post(a)})["action"][0]
                                        for a in chunk[:,:10].transpose(0,1)]).cpu().numpy()

                return libero_inference(conn, job, predict, policy.reset, torch, snapshot(job))
        elif pair.startswith("gr00t-"):
            from reuse import ReuseController
            if pair.endswith("-libero"):
                from execution import make_policy, obs_for_policy, actions_to_env
                policy, ctrl = make_policy("libero_spatial")

                def conduct(job, measure):
                    forward = measure(policy.get_action)

                    def predict(raw, seed):
                        ctrl.begin(seed)
                        action,_ = forward(obs_for_policy(raw, policy))
                        if ctrl.reused != len(plan):
                            raise ValueError("GR00T reused branch count differs")
                        return actions_to_env(action)

                    return libero_inference(conn, job, predict, policy.reset, torch, snapshot(job))
            else:
                sys.path.insert(0, str(G))
                from gr00t.data.embodiment_tags import EmbodimentTag
                from gr00t.policy.gr00t_policy import Gr00tPolicy
                rc = load_module("groot_kitchen_runner", R/"run.py")
                env["PYTHONPATH"] = ":".join(map(str, (
                    R/"cache/sim-overlay", X/"sim-overlay",
                    R/"upstream/external_dependencies/robocasa", X/"robosuite-src")))
                conn = pipe_worker(stack, [env["TH_ROBO_PY"],str(R/"sim_worker.py"),"--fd"], env)
                policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON,str(rc.MODELDIR),device="cuda:0")
                ctrl = ReuseController(policy.model.action_head)

                def conduct(job, measure):
                    forward = measure(policy.get_action)

                    def sync_forward(raw):
                        torch.cuda.synchronize()
                        out = forward(raw)
                        torch.cuda.synchronize()
                        return out

                    cfg = dict(steps=n, plan=plan)
                    with patch.object(policy, "get_action", sync_forward):
                        row = rc.run_episode(conn, policy, ctrl, condition, cfg, job["task"], job["seed"], Lock())
                    return dict(success=row["success"],steps=row["env_steps"],calls=row["calls"],
                                latency_ms=row["query_wall_ms"], initial_state=row["initial_state_sha256"],
                                initial_observation=row["initial_rgb_sha256"],instruction=row["instruction"])
            if ctrl.head.num_inference_timesteps != n:
                raise ValueError("GR00T checkpoint default denoising steps differ")
            def select_condition():
                ctrl.configure(n, plan)
                return None

            modules = [(i,b,m) for i,block in enumerate(ctrl.blocks)
                       for b,m in (("attn",block.attn1),("mlp",block.ff))]
        else:
            sys.path.insert(0, str(X))
            from run_server import load_model
            from action_reuse import ActionReuse
            torch.set_float32_matmul_precision("highest")
            model = load_model()
            engine = ActionReuse(model)
            modules = [(i,b,getattr(layer,b)) for i,layer in enumerate(model.dit.layers) for b in BRANCHES]
            env["PYTHONPATH"] = ":".join(map(str,(X/"sim-overlay",X/"sim-source",X/"robosuite-src")))
            conn = pipe_worker(stack, [env["TH_ROBO_PY"], __file__, "xr-worker"], env)

            def select_condition():
                return None

            def conduct(job, measure):
                return xr_inference(conn, model, engine, job, plan, measure, n)

        if len(modules) != layers*2:
            raise ValueError("Unexpected number of action-expert layers")
        for condition in conditions:
            plan, map_sha = ([], None) if profile else static_map(pair, work, condition)
            map_obj = select_condition()
            checked_pi = False
            remaining_warmup = warmup_calls
            for job in selected:
                base = work/"profile"/job["id"] if profile else work/"eval"/condition
                target = base/"episode.json" if profile else base/f"{job['id']}.json"
                if target.is_file():
                    prior = read(target)
                    if ((prior["job"], prior["condition"], prior["map_sha256"], prior["steps_native"])
                            != (job, condition, map_sha, n)
                            or any(prior[key] != value for key, value in runtime.items())
                            or type(prior["success"]) is not bool
                            or not 0 < prior["steps_env"] <= job["cap"]):
                        raise ValueError(f"Resume mismatch: {target}")
                    if profile and not (base/"samples.csv").is_file():
                        raise ValueError(f"Missing completed profile CSV: {base}")
                    raw_snapshot = snapshot(job)
                    if raw_snapshot is not None and not raw_snapshot.is_file():
                        raise ValueError(f"Missing saved observation for completed rollout: {target}")
                    continue
                context = BranchCosineRecorder(modules,n,base/"samples.csv") if profile else nullcontext()
                with context as recorder:
                    row = conduct(job, recorder.wrap if profile else lambda fn:fn)
                times = row.pop("latency_ms")
                if (len(times) != row["calls"] or row["calls"] < 1 or not 0 < row["steps"] <= job["cap"]
                        or any(not math.isfinite(t) or t <= 0 for t in times)):
                    raise ValueError(f"Invalid rollout result: {job['id']}")
                if profile and recorder.calls != row["calls"]:
                    raise ValueError("Profile observations do not match episode")
                discard = min(remaining_warmup,len(times))
                remaining_warmup -= discard
                row.update(job=job, condition=condition, steps_native=n, steps_env=row["steps"],
                           map_sha256=map_sha, run_shard=list(shard), **runtime,
                           latency_ms=[] if profile else times,
                           latency_context=None if profile else "rollout diagnostic; renderer and other policy workers may overlap",
                           latency_include_from=None if profile else discard)
                row["steps"] = n
                save(target,row)
                print(pair, condition, job["id"], row["success"], row["calls"], flush=True)


def report(pair, work):
    _,_,thresholds = SPECS[pair]
    planned = list(jobs(pair,False))
    baseline = None
    timing_manifest = None
    summary, by_task = [], []

    def runtime(row):
        return tuple(row[k] for k in ("hostname","gpu","gpu_uuid","torch_version","cuda_version"))
    for condition in ("dense", *[f"th{t}" for t in thresholds]):
        plan, map_sha = static_map(pair,work,condition)
        rows = [read(work/"eval"/condition/f"{job['id']}.json") for job in planned]
        for job,row in zip(planned,rows,strict=True):
            if (row["job"]!=job or row["condition"]!=condition or row["map_sha256"]!=map_sha):
                raise ValueError("Episode or map mismatch")
        devices = {runtime(row) for row in rows}
        if len(devices)!=1:
            raise ValueError("Mixed runtime/device in condition")
        if condition=="dense":
            baseline = rows
        if devices != {runtime(baseline[0])}:
            raise ValueError("Baseline and map were run under different runtimes/devices")
        if any((a["initial_state"],a["instruction"])!=(b["initial_state"],b["instruction"])
               for a,b in zip(baseline,rows,strict=True)):
            raise ValueError("Baseline and mapped rollout initial states/instructions differ")
        if pair.endswith("-libero"):
            latency = read(work/"latency"/f"{condition}.json")
            if (latency["condition"],latency["pair"],latency["map_sha256"],runtime(latency)) != (
                    condition,pair,map_sha,runtime(baseline[0])):
                raise ValueError("Isolated timing condition or runtime differs")
            if timing_manifest is None:
                timing_manifest = latency["input_manifest_sha256"]
            if latency["input_manifest_sha256"] != timing_manifest:
                raise ValueError("Timing inputs differ between conditions")
            samples = {sample["episode_id"]:sample for sample in latency["samples"]}
            if len(latency["samples"]) != len(planned) or set(samples) != {job["id"] for job in planned}:
                raise ValueError("Incomplete isolated latency observations")
            for episode in baseline:
                sample = samples[episode["job"]["id"]]
                if (sample["initial_observation_sha256"] != episode["initial_observation"] or
                        sample["noise_seed"] != episode["job"]["seed"]*1000 or
                        (condition=="dense" and sample["action_sha256"]!=episode["first_action_sha256"])):
                    raise ValueError("Replay differs from held-out dense inputs or action")
            by_episode_time = {k:[v["policy_ms"]] for k,v in samples.items()}
        else:
            by_episode_time = {row["job"]["id"]:row["latency_ms"][row["latency_include_from"]:] for row in rows}
        values = [t for timings in by_episode_time.values() for t in timings]
        if not values or any(not math.isfinite(t) or t <= 0 for t in values):
            raise ValueError("Invalid latency samples")
        misses = sum(a["initial_observation"] != b["initial_observation"]
                     for a,b in zip(baseline,rows,strict=True))
        med = float(np.median(values))
        summary.append(dict(condition=condition, episodes=len(rows), success=sum(r["success"] for r in rows),
                            success_pct=100*sum(r["success"] for r in rows)/len(rows),
                            gained=sum(not a["success"] and b["success"] for a,b in zip(baseline,rows,strict=True)),
                            lost=sum(a["success"] and not b["success"] for a,b in zip(baseline,rows,strict=True)),
                            initial_observation_hash_mismatches=misses, timed_calls=len(values),
                            median_ms=med, p90_ms=float(np.percentile(values,90)),
                            speedup_vs_dense=summary[0]["median_ms"]/med if summary else 1.0,
                            reuse_cells=len(plan), gpu=rows[0]["gpu"]))
        task_keys = dict.fromkeys((job.get("suite","kitchen24"),job["task"]) for job in planned)
        for suite,task in task_keys:
            subset = [r for r in rows if (r["job"].get("suite","kitchen24"),r["job"]["task"]) == (suite,task)]
            timings = [t for r in subset for t in by_episode_time[r["job"]["id"]]]
            by_task.append(dict(condition=condition, suite=suite, task=task, episodes=len(subset),
                                success=sum(r["success"] for r in subset), timed_calls=len(timings),
                                median_ms=float(np.median(timings)) if timings else "",
                                p90_ms=float(np.percentile(timings,90)) if timings else ""))
    for name,records in (("summary.csv",summary),("by_task.csv",by_task)):
        with (work/name).open("w",newline="") as f:
            writer = csv.DictWriter(f, list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(summary,indent=2))


def main():
    parser = ArgumentParser()
    parser.add_argument("phase",choices=("plan","profile","fit","eval","report","xr-worker"))
    parser.add_argument("fd",nargs="?",type=int)
    parser.add_argument("--pair",choices=SPECS)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--condition",default="dense")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--shard",default="0/1")
    parser.add_argument("--only",action="append",default=[])
    parser.add_argument("--all-conditions",action="store_true")
    a = parser.parse_args()
    if a.phase=="xr-worker":
        xr_worker(a.fd)
        return
    if a.phase=="plan":
        result={p:{"thresholds":SPECS[p][2],
                   "profile":list(jobs(p,True)), "eval":list(jobs(p,False))} for p in SPECS}
        print(json.dumps(result,indent=2))
        return
    if a.pair is None or a.out is None:
        parser.error("--pair and --out are required")
    work=a.out.resolve()/a.pair
    if a.phase=="fit":
        fit(a.pair,work)
    elif a.phase=="report":
        report(a.pair,work)
    else:
        profile=a.phase=="profile"
        i,n = map(int,a.shard.split("/"))
        if not 0<=i<n:
            parser.error("Invalid shard: use zero-based index/positive shard count")
        conditions = ["dense-profile"] if profile else [a.condition]
        if a.all_conditions and not profile:
            conditions = ["dense", *[f"th{t}" for t in SPECS[a.pair][2]]]
        lockdir = work / ".locks"
        lockdir.mkdir(parents=True, exist_ok=True)
        with (lockdir/f"{a.phase}-{i}-of-{n}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(a.pair,work,profile,conditions,a.limit,(i,n),a.only)


if __name__=="__main__":
    main()
