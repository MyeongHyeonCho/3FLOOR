"""Run paired GR00T episodes via the pinned LeRobot simulator wrapper."""
import argparse
import fcntl
import gc
import json
import os
import subprocess
import time
from multiprocessing import Pipe
from multiprocessing.connection import wait
from contextlib import ExitStack
import hashlib
from pathlib import Path
import numpy as np
import torch
from execution import ROOT, make_policy, obs_for_policy, actions_to_env

SUITES = ("libero_spatial", "libero_10")
TASKS = {"libero_spatial": list(range(10)), "libero_10": [0, 8, 9]}
NINIT = {"libero_spatial": 10, "libero_10": 20}
CALIB = {"libero_spatial": 2, "libero_10": 5}
SEED = {"libero_spatial": 1000, "libero_10": 5000}


def episode_stream(con, suite, task, init, policy, ctrl, collect=False, keep_trace=False,
                   isolate_rng=False, verify_observations=False):
    seed = SEED[suite] + 100 * task + init
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy.reset()
    con.send((suite, task, init, seed, keep_trace))
    saved = ROOT / "observations" / f"{suite}_t{task}_i{init}"
    if collect:
        saved.mkdir(parents=True, exist_ok=True)
    n_calls = reused = 0
    start = time.perf_counter()
    latencies = []
    action_trace = []
    rng = None
    if isolate_rng:
        rng = torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()
    while True:
        result = yield
        if isinstance(result, dict):
            raise RuntimeError(result["error"])
        obs, step, horizon, done, success, frames = result
        if done:
            break
        noise_seed = seed * 1000 + n_calls
        if verify_observations:
            with np.load(saved / f"c{n_calls:03d}.npz", allow_pickle=False) as prior:
                for name in (*obs, "noise_seed"):
                    value = noise_seed if name == "noise_seed" else obs[name]
                    if not np.array_equal(prior[name], value):
                        raise ValueError(f"Concurrent simulator differs at {saved.name} c{n_calls} {name}")
        if collect:
            np.savez(saved / f"c{n_calls:03d}.npz", **obs, noise_seed=np.int64(noise_seed))
        if rng is not None:
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            np.random.set_state(rng[2])
        batch = obs_for_policy(obs, policy)
        ctrl.begin(noise_seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            action, _ = policy.get_action(batch)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)
        if ctrl.reused != len(ctrl.plan):
            raise ValueError(f"Applied {ctrl.reused} of {len(ctrl.plan)} planned reuse cells")
        reused += ctrl.reused
        actions = actions_to_env(action)
        if keep_trace:
            action_trace.extend(actions)
        con.send(actions)
        n_calls += 1
        if rng is not None:
            rng = torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state()
    record = dict(suite=suite, task=task, init=init, seed=seed, success=bool(success), env_steps=step,
                  max_steps=horizon, n_calls=n_calls, reused_cells_total=reused,
                  rollout_s=time.perf_counter()-start, policy_ms=latencies)
    if collect:
        marker = saved / "complete.json"
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(marker)
    trace = (frames, np.asarray(action_trace[:step], dtype=np.float32)) if frames else None
    return record, trace


def episodes(connections, jobs, policy, ctrl, record_traces, verify_observations=False):
    """Overlap simulation only. The scheduler executes every model query singly."""
    waiting = {}
    jobs = iter(jobs)
    free = list(connections)
    while free or waiting:
        while free:
            con = free.pop()
            job = next(jobs, None)
            if job is None:
                continue
            suite, task, init, collect = job
            stream = episode_stream(con, suite, task, init, policy, ctrl, collect, record_traces(),
                                    len(connections) > 1, verify_observations)
            next(stream)
            waiting[con] = stream
        if not waiting:
            break
        for con in wait(waiting):
            stream = waiting[con]
            try:
                stream.send(con.recv())
            except StopIteration as completed:
                del waiting[con]
                free.append(con)
                yield completed.value


def start_simulators(stack, count):
    connections = []
    child_env = {**os.environ, "PYTHONPATH": str(ROOT / "cache/sim-overlay") + ":" + str(ROOT)}
    for _ in range(count):
        con, child = Pipe()
        sim = subprocess.Popen([os.environ["SIM_PYTHON"], str(ROOT/"simulation.py"), str(child.fileno())],
                               env=child_env, pass_fds=[child.fileno()])
        child.close()
        stack.callback(stop_simulator, con, sim)
        connections.append(con)
    return connections


def stop_simulator(con, sim):
    try:
        con.send(None)
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    con.close()
    try:
        sim.wait(timeout=30)
    except subprocess.TimeoutExpired:
        sim.terminate()
        sim.wait(timeout=15)


def worker_count(requested):
    if requested:
        return requested
    # Extra renderers are enabled after the Xiaomi run, when the 32 GB GPU can
    # accommodate the other planned GR00T policy and a RoboCasa rendering context.
    import xml.etree.ElementTree as ET
    gpu = ET.fromstring(subprocess.check_output(["nvidia-smi","-i","0","-q","-x"])).find("gpu")
    peers = []
    for p in gpu.findall("processes/process_info"):
        try:
            proc = Path("/proc") / p.findtext("pid")
            cmd = (proc / "cmdline").read_bytes().replace(b"\x00",b" ").decode(errors="replace")
            peers.append((p.findtext("type"), cmd + " " + str((proc / "cwd").resolve())))
        except (FileNotFoundError, PermissionError):
            continue
    if any("xiaomi-server" in p for _,p in peers):
        return 1
    kitchen = any("C" in kind and "groot16-robocasa" in p for kind,p in peers)
    free = int(gpu.findtext("fb_memory_usage/free").split()[0])
    reserve = 2300 if kitchen else 13000
    return min(3, max(1, (free - reserve) // 1200))


def verify_concurrency(cons, policy, ctrl, suite):
    marker = ROOT / "results" / f"conformance_{suite}_{len(cons)}workers.json"
    signature = hashlib.sha256((ROOT / "run_libero.py").read_bytes() + (ROOT / "simulation.py").read_bytes()).hexdigest()
    if marker.is_file() and json.loads(marker.read_text()).get("runner_sha256") == signature:
        return
    ctrl.configure(10)
    jobs = [(suite,0,i,False) for i in (0,1)]
    checked = []
    for row, _ in episodes(cons, jobs, policy, ctrl, lambda: False, verify_observations=True):
        prior = json.loads((ROOT/"observations"/f"{suite}_t0_i{row['init']}"/"complete.json").read_text())
        for key in ("seed","env_steps","success","n_calls","max_steps"):
            if row[key] != prior[key]:
                raise RuntimeError(f"Concurrent B=1 verification failed: {row}, {prior}")
        checked.append([row["init"],row["n_calls"]])
    marker.write_text(json.dumps({"runner_sha256":signature,"identical_observations_at_every_call":checked,
                                 "workers":len(cons),"policy_batch":1})+"\n")


def save_failure(root, row, trace):
    import imageio.v2 as imageio
    from PIL import Image
    destination = root / "failures"
    destination.mkdir(parents=True, exist_ok=True)
    stem = f"{row['suite']}_t{row['task']}_i{row['init']}"
    frames, actions = trace
    if len(actions) != row["env_steps"] or len(frames) != (row["env_steps"] + 3) // 4:
        raise ValueError("Failure trace incomplete")
    np.savez_compressed(destination / (stem + "_actions.npz"), actions=actions.astype(np.float16))
    small = [np.asarray(Image.fromarray(frame).resize((128, 128))) for frame in frames]
    imageio.mimsave(destination / (stem + ".gif"), small, duration=0.12)
    summary = dict(episode=stem, env_steps=len(actions), n_calls=row["n_calls"],
                   final_xyz_cumsum=actions[:, :3].sum(0).round(3).tolist(),
                   gripper_sign_changes=int(np.count_nonzero(np.diff(np.sign(actions[:, 6])))),
                   action_abs_mean=np.abs(actions).mean(0).round(3).tolist())
    (destination / (stem + ".json")).write_text(json.dumps(summary))


def config(name):
    if name in ("base10", "native4"):
        return (10 if name == "base10" else 4), []
    if name.startswith("S") and name[1:].isdigit() and 1 <= int(name[1:]) <= 10:
        return int(name[1:]), []
    if name == "U_r4":
        return 10, [(s,l,m) for s in [1,3,5,7] for l in range(32) for m in ("attn","mlp")]
    cfg = json.loads((ROOT / "results/calibration/maps" / (name + ".json")).read_text())
    return cfg["steps"], cfg["plan"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=SUITES, nargs="+", default=SUITES)
    ap.add_argument("--configs", nargs="+", default=["base10"])
    ap.add_argument("--phase", choices=["calibration", "remainder", "all"], default="all")
    ap.add_argument("--only", help="task:init; diagnostic records stored separately")
    ap.add_argument("--workers", type=int, choices=range(1,5), help="simulator workers; policy batch is always 1")
    args = ap.parse_args()
    for suite in args.suite:
        policy, ctrl = make_policy(suite)
        nworkers = worker_count(args.workers) if not args.only else 1
        if args.phase == "calibration":
            nworkers = 1
        print(f"LIBERO {suite}: {nworkers} simulator(s), one policy, inference batch 1",flush=True)
        with ExitStack() as stack:
            cons = start_simulators(stack,nworkers)
            if nworkers > 1:
                try:
                    verify_concurrency(cons,policy,ctrl,suite)
                except (AssertionError, ValueError, RuntimeError, EOFError, ConnectionError) as exc:
                    print(f"Parallel conformance failed for {suite}; continuing with one simulator: {exc!r}", flush=True)
                    stack.close()
                    torch.cuda.empty_cache()
                    nworkers = 1
                    cons = start_simulators(stack,nworkers)
            for name in args.configs:
                steps, plan = config(name)
                ctrl.configure(steps, plan)
                folder = ROOT / "results" / ("smoke" if args.only else "libero") / name / suite
                folder.mkdir(parents=True, exist_ok=True)
                lock = (folder / ".lock").open("a")
                fcntl.flock(lock, fcntl.LOCK_EX)
                with lock, (folder / "episodes.jsonl").open("a+") as out:
                    out.seek(0)
                    previous = list(map(json.loads,out))
                    finished = {(r["task"],r["init"]) for r in previous}
                    failure_dir = folder.parent / "failures"
                    n_traces = len(list(failure_dir.glob("*.json")))
                    for old in previous:
                        stem = f"{suite}_t{old['task']}_i{old['init']}"
                        if n_traces >= 3:
                            break
                        if old["success"] or (failure_dir / (stem + ".json")).exists():
                            continue
                        replay_job = [(suite,old["task"],old["init"],False)]
                        replay, trace = next(episodes(cons[:1],replay_job,policy,ctrl,lambda: True))
                        if trace is not None and old["env_steps"] == replay["env_steps"]:
                            save_failure(folder.parent,replay,trace)
                            n_traces += 1
                    jobs = []
                    for task in TASKS[suite]:
                        for init in range(NINIT[suite]):
                            if args.only and args.only != f"{task}:{init}":
                                continue
                            eligible = init < CALIB[suite]
                            if args.phase == "calibration" and not eligible or args.phase == "remainder" and eligible:
                                continue
                            if (task,init) not in finished:
                                jobs.append((suite,task,init,name=="base10" and eligible and not args.only))
                    for r, trace in episodes(cons,jobs,policy,ctrl,lambda: n_traces < 3):
                        if trace is not None and n_traces < 3:
                            save_failure(folder.parent,r,trace)
                            n_traces += 1
                        r.update(config=name, steps=steps, inference_batch=1, simulators=nworkers)
                        out.write(json.dumps(r)+"\n"); out.flush(); os.fsync(out.fileno())
                        print(name,suite,r["task"],r["init"],r["success"],r["env_steps"],round(r["rollout_s"],1),flush=True)
        del ctrl, policy
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
