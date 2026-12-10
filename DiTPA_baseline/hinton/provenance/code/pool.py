"""GPU worker pool for exp5 (DiTPA S2 baseline): both GPUs, as many workers as memory allows (latency is not measured
here). Work = unit files <work>/units/<id>.json; a worker claims a unit with O_EXCL (<work>/claims/<id>, holds its
pid), writes its outputs, then touches <work>/done/<id>. The pool only launches/reaps workers:

  python3 pool.py --work W --name NAME --need-gib 10 [--max-per-gpu 4] [--gpus 0,1] -- <worker cmd ...>

- launch on GPU g while (units not done and not claimed by a live worker) and free(g) >= need + margin and
  workers(g) < max, at most one launch per GPU per --stagger seconds (the new worker must finish loading first);
- each worker gets CUDA_VISIBLE_DEVICES=g (PCI order), MUJOCO_EGL_DEVICE_ID = EGL index of g (hinton: reversed),
  EXP5_GPU=g and EXP5_MEM_CAP_GIB (torch allocator cap, so it cannot push other users' jobs out of memory);
- a worker that dies frees its claims; an out-of-memory death lowers that GPU's max by one (min 1) and the units are
  retried; any other failure of the same unit twice stops the pool (exit 1).
Other users' processes are never touched. Progress -> <work>/POOL.log and the exp STATUS file.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EGL = {0: 1, 1: 0}          # hinton: EGL device order is the reverse of CUDA/nvidia-smi
OOM = ("out of memory", "outofmemoryerror", "cublas_status_alloc_failed", "cuda error: out of memory")


def status(msg, work=None):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(HERE / "STATUS", "a") as f:
        f.write(line + "\n")
    if work is not None:
        with open(Path(work) / "POOL.log", "a") as f:
            f.write(line + "\n")


def free_mib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                  text=True)
    return {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}


def alive(pid):
    return Path(f"/proc/{pid}").exists()


def pending(work):
    units = sorted(p.stem for p in (work / "units").glob("*.json"))
    return [u for u in units if not (work / "done" / u).exists()]


def claimed_live(work):
    out = set()
    for c in (work / "claims").glob("*"):
        try:
            pid = int(c.read_text().split()[0])
        except (ValueError, IndexError, OSError):
            continue
        if alive(pid) and not (work / "done" / c.name).exists():
            out.add(c.name)
    return out


def clear_claims(work, pid):
    freed = []
    for c in (work / "claims").glob("*"):
        try:
            if int(c.read_text().split()[0]) == pid and not (work / "done" / c.name).exists():
                c.unlink()
                freed.append(c.name)
        except (ValueError, IndexError, OSError):
            pass
    return freed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--need-gib", type=float, default=10)
    ap.add_argument("--margin-gib", type=float, default=1.5)
    ap.add_argument("--cap-gib", type=float, default=None, help="torch allocator cap per worker (default need)")
    ap.add_argument("--max-per-gpu", type=int, default=4)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--stagger", type=float, default=75)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    work = a.work.resolve()
    for d in ("claims", "done", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    maxg = {g: a.max_per_gpu for g in gpus}
    nxt = {g: 0.0 for g in gpus}
    procs = {}          # pid -> (Popen, gpu, logpath)
    fails = {}          # unit -> non-OOM failure count
    n_launch = 0
    total = len(list((work / "units").glob("*.json")))
    status(f"pool {a.name}: start, {len(pending(work))}/{total} units pending, gpus {gpus}, need {a.need_gib} GiB", work)
    last_report = 0.0
    while True:
        # reap
        for pid, (p, g, log) in list(procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            del procs[pid]
            freed = clear_claims(work, pid)
            if rc == 0:
                continue
            tail = log.read_text(errors="ignore")[-6000:].lower()
            if "deferred, nothing allocated" in tail:  # worker GPU admission (claims.gpu_admission): back off only
                nxt[g] = time.time() + 90
                continue
            if any(m in tail for m in OOM):
                maxg[g] = max(1, maxg[g] - 1)
                nxt[g] = time.time() + 120
                status(f"pool {a.name}: worker {pid} on GPU{g} OOM -> max {maxg[g]} on GPU{g}, retry {freed}", work)
            else:
                for u in freed:
                    fails[u] = fails.get(u, 0) + 1
                status(f"pool {a.name}: worker {pid} on GPU{g} failed rc={rc} (units {freed}); log {log}", work)
                if any(fails[u] >= 2 for u in freed) or (not freed and rc != 0 and n_launch > 3 * len(gpus) + 6):
                    for q, _, _ in procs.values():
                        q.terminate()
                    status(f"pool {a.name}: ABORT (repeated failure)", work)
                    sys.exit(1)
        todo = pending(work)
        if not todo and not procs:
            status(f"pool {a.name}: DONE ({total} units)", work)
            return
        unclaimed = [u for u in todo if u not in claimed_live(work)]
        if unclaimed:
            fm = free_mib()
            for g in sorted(gpus, key=lambda x: -fm.get(x, 0)):
                on_g = sum(1 for _, gg, _ in procs.values() if gg == g)
                if on_g >= maxg[g] or time.time() < nxt[g] or len(unclaimed) <= sum(
                        1 for _ in procs) - len(claimed_live(work)):
                    continue
                if fm.get(g, 0) < (a.need_gib + a.margin_gib) * 1024:
                    continue
                env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(g),
                           MUJOCO_EGL_DEVICE_ID=str(EGL[g]), EXP5_GPU=str(g),
                           EXP5_MEM_CAP_GIB=str(a.cap_gib or a.need_gib), EXP2_MEM_CAP_GIB=str(a.cap_gib or a.need_gib))
                n_launch += 1
                log = work / "logs" / f"{a.name}_w{n_launch:03d}_gpu{g}.log"
                p = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
                procs[p.pid] = (p, g, log)
                nxt[g] = time.time() + a.stagger
                status(f"pool {a.name}: launch worker {p.pid} on GPU{g} (free {fm[g]} MiB, {on_g + 1} on GPU{g}, "
                       f"{len(todo)} units pending)", work)
                break
        if time.time() - last_report > 600:
            last_report = time.time()
            status(f"pool {a.name}: {total - len(todo)}/{total} done, workers "
                   f"{ {g: sum(1 for _, gg, _ in procs.values() if gg == g) for g in gpus} }", work)
        time.sleep(10)


if __name__ == "__main__":
    main()
