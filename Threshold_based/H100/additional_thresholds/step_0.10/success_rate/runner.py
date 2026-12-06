from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import csv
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
TH_X = ("0.96", "0.94", "0.92", "0.90", "0.88")
SPECS = {
    "pi-libero": (10, 18, TH_G),
    "gr00t-libero": (4, 32, TH_G),
    "gr00t-robocasa": (4, 32, (*TH_G, "0.92", "0.90", "0.88", "0.86", "0.82", "0.78", "0.68", "0.58")),
    "xiaomi-robocasa": (5, 36, (*TH_X, "0.86", "0.84", "0.82", "0.80", "0.76", "0.72", "0.62", "0.52")),
}
LIB = {"libero_spatial": (range(10), 1000, 280),
       "libero_10": ((0, 8, 9), 5000, 520)}
KITCHEN = json.loads((E/"robocasa24.json").read_text())["task_horizons_Xiaomi"]
BRANCHES = ("attn", "mlp")
LATENCY_SEEDS = (0, 1)
EVAL_SCHEDULES = {"success": "success-only", "latency": "latency-two-seeds"}


def jobs(pair, profile):
    if pair.endswith("-libero"):
        for suite, (tasks, base, cap) in LIB.items():
            for task, init in product(tasks, (20, 21) if profile else range(10)):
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


def xr_worker(fd, collect_latency=True):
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
        policy_class = Policy if collect_latency else sim.xr.EvalClient
        policy = policy_class.__new__(policy_class)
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


def libero_inference(conn, job, predict, reset, torch):
    reset()
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    conn.send((job["suite"], job["task"], job["init"], job["seed"], False))
    times, first, raw_hash, instruction = [], None, None, None
    while True:
        raw, step, horizon, done, success, _ = recv(conn)
        if horizon != job["cap"]:
            raise ValueError("LIBERO horizon differs from manifest")
        if done:
            break
        if not times:
            state = ("pos", "quat", "gripper")
            first = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in state)).hexdigest()
            raw_hash = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in (*state,"image","wrist"))).hexdigest()
            instruction = str(raw["prompt"])
        torch.cuda.synchronize()
        start = time.perf_counter()
        actions = predict(raw, job["seed"]*1000+len(times))
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        conn.send(actions)
    return dict(success=bool(success), steps=step, calls=len(times), latency_ms=times,
                initial_state=first, initial_observation=raw_hash, instruction=instruction)


def run(pair, work, profile, condition, limit, *, evaluation="original"):
    import torch
    from cosine_pilot import BranchCosineRecorder

    n, layers, _ = SPECS[pair]
    if evaluation != "original" and (profile or not pair.endswith("-robocasa")):
        raise ValueError("Split evaluation applies only to H100 RoboCasa results")
    collect_latency = evaluation != "success"
    evaluation_schedule = EVAL_SCHEDULES.get(evaluation)
    eval_dir = "latency" if evaluation == "latency" else "eval"
    if evaluation == "latency":
        from uuid import uuid4
        timing_session = uuid4().hex
    plan, map_sha = ([], None) if profile else static_map(pair, work, condition)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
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
                nested = {}
                for k,l,b in plan:
                    nested.setdefault(str(k),{}).setdefault(str(l),[]).append(b)
                map_obj = dict(num_steps=n, map=nested, guards=dict(
                    always_compute_steps=[0], max_consecutive_reuse=None))
                reuse.validate(map_obj)
                reuse.apply_reuse_map(policy, map_obj, compile_mode=None, exact_opts=None)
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

                return libero_inference(conn, job, predict, policy.reset, torch)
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

                    return libero_inference(conn, job, predict, policy.reset, torch)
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
                        if collect_latency:
                            row = rc.run_episode(conn, policy, ctrl, condition, cfg, job["task"], job["seed"], Lock())
                        else:
                            from groot_success import run_episode
                            row = run_episode(rc, conn, policy, ctrl, condition, cfg, job["task"], job["seed"])
                    return dict(success=row["success"],steps=row["env_steps"],calls=row["calls"],
                                latency_ms=row.get("query_wall_ms", []), initial_state=row["initial_state_sha256"],
                                initial_observation=row["initial_rgb_sha256"],instruction=row["instruction"])
            if ctrl.head.num_inference_timesteps != n:
                raise ValueError("GR00T checkpoint default denoising steps differ")
            ctrl.configure(n, plan)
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
            phase = "xr-worker" if collect_latency else "xr-worker-untimed"
            conn = pipe_worker(stack, [env["TH_ROBO_PY"], __file__, phase], env)

            def conduct(job, measure):
                return xr_inference(conn, model, engine, job, plan, measure, n)

        if len(modules) != layers*2:
            raise ValueError("Unexpected number of action-expert layers")
        remaining_warmup = warmup_calls
        requested = jobs(pair, profile)
        if evaluation == "latency":
            requested = (job for job in requested if job["seed"] in LATENCY_SEEDS)
        for job in list(requested)[:limit]:
            base = work/"profile"/job["id"] if profile else work/eval_dir/condition
            target = base/"episode.json" if profile else base/f"{job['id']}.json"
            if target.is_file():
                prior = read(target)
                if (prior["job"],prior["condition"],prior["map_sha256"]) != (job,condition,map_sha):
                    raise ValueError(f"Resume mismatch: {target}")
                if evaluation_schedule and prior.get("evaluation_schedule") != evaluation_schedule:
                    raise ValueError(f"Resume schedule mismatch: {target}")
                if profile and not (base/"samples.csv").is_file():
                    raise ValueError(f"Missing completed profile CSV: {base}")
                continue
            context = BranchCosineRecorder(modules,n,base/"samples.csv") if profile else nullcontext()
            with context as recorder:
                row = conduct(job, recorder.wrap if profile else lambda fn:fn)
            times = row.pop("latency_ms")
            if row["calls"] < 1 or not 0 < row["steps"] <= job["cap"]:
                raise ValueError(f"Invalid rollout result: {job['id']}")
            if collect_latency and (len(times) != row["calls"]
                    or any(not math.isfinite(t) or t <= 0 for t in times)):
                raise ValueError(f"Invalid latency sample: {job['id']}")
            if profile and recorder.calls != row["calls"]:
                raise ValueError("Profile observations do not match episode")
            discard = min(remaining_warmup,len(times))
            remaining_warmup -= discard
            row.update(job=job, condition=condition, steps_native=n, steps_env=row["steps"],
                       map_sha256=map_sha, gpu=torch.cuda.get_device_name(),
                       gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                       hostname=platform.node(),
                       torch_version=torch.__version__, cuda_version=torch.version.cuda,
                       latency_ms=[] if profile or not collect_latency else times,
                       latency_include_from=None if profile or not collect_latency else discard)
            if evaluation_schedule:
                row["evaluation_schedule"] = evaluation_schedule
            if evaluation == "latency":
                row["timing_session"] = timing_session
            row["steps"] = n
            save(target,row)
            print(pair, condition, job["id"], row["success"], row["calls"], flush=True)


def report(pair, work):
    _,_,thresholds = SPECS[pair]
    planned = list(jobs(pair,False))
    baseline = None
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
        values = [t for row in rows for t in row["latency_ms"][row["latency_include_from"]:]]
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
            timings = [t for r in subset for t in r["latency_ms"][r["latency_include_from"]:]]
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
    parser.add_argument("phase",choices=("plan","profile","fit","eval","eval-success","eval-latency",
                                         "report","report-split","xr-worker","xr-worker-untimed"))
    parser.add_argument("fd",nargs="?",type=int)
    parser.add_argument("--pair",choices=SPECS)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--condition",default="dense")
    parser.add_argument("--limit",type=int)
    a = parser.parse_args()
    if a.phase in ("xr-worker", "xr-worker-untimed"):
        xr_worker(a.fd, collect_latency=(a.phase == "xr-worker"))
        return
    if a.phase=="plan":
        result={p:{"thresholds":SPECS[p][2],
                   "profile":list(jobs(p,True)), "eval":list(jobs(p,False))} for p in SPECS}
        for pair, spec in result.items():
            if pair.endswith("-robocasa"):
                spec["latency"] = [job for job in spec["eval"] if job["seed"] in LATENCY_SEEDS]
        print(json.dumps(result,indent=2))
        return
    if a.pair is None or a.out is None:
        parser.error("--pair and --out are required")
    work=a.out.resolve()/a.pair
    if a.phase == "eval-latency":
        selection_path = a.out.resolve() / "latency-selection.json"
        if not selection_path.is_file():
            selection_path = a.out.resolve() / "latency-hold.json"
        if selection_path.is_file():
            selection = read(selection_path)
            if (a.pair, a.condition) != (selection["pair"], selection["condition"]):
                parser.error("The revised timing plan permits one model-condition pair only")
    if a.phase=="fit":
        fit(a.pair,work)
    elif a.phase=="report":
        report(a.pair,work)
    elif a.phase=="report-split":
        from split_report import report_split
        report_split(sys.modules[__name__], a.pair, work)
    else:
        profile=a.phase=="profile"
        condition="dense-profile" if profile else a.condition
        phases = {"eval-success": "success", "eval-latency": "latency"}
        run(a.pair,work,profile,condition,a.limit,evaluation=phases.get(a.phase, "original"))


if __name__=="__main__":
    main()
