"""Schedule the 5090 protocol using disjoint rollout shards and isolated replay."""
from collections import deque
from pathlib import Path
import json
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
PAIRS = ("pi-libero", "gr00t-libero")
CONDS = ("dense", "th0.84", "th0.82", "th0.80", "th0.78")
QA_IDS = ("libero_spatial_t00_i00", "libero_10_t00_i00")
OOM_MARKERS = ("out of memory", "outofmemoryerror", "cublas_status_alloc_failed", "cannot allocate memory")


def atomic(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    temp.replace(path)


def launch(mode, pair, path, log, extra=()):
    cmd = ["/bin/bash", str(ROOT/"run-pair-5090.sh"), mode, pair]
    if mode != "timing":
        cmd.extend(["--out", str(path)])
    with log.open("a") as stream:
        return subprocess.Popen(cmd + list(extra), stdout=stream, stderr=subprocess.STDOUT)


def run_one(mode, pair, path, name, extra=()):
    logfile = LOGS/name
    code = launch(mode,pair,path,logfile,extra).wait()
    if code:
        raise RuntimeError(f"{pair} {mode} exited with {code}. See {logfile}")


def gmem():
    line = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,memory.used",
         "--format=csv,noheader,nounits"], text=True,
    ).strip()
    return tuple(map(int,line.split(",")))


def overlapped(jobs, initial_cap):
    """Use at most three resident models; retry OOM shards with reduced concurrency."""
    queue = deque((pair,path,name,extra,0) for pair,path,name,extra in jobs)
    active = []
    copies = initial_cap
    next_admission = 0
    errors = []
    peak_used = gmem()[1]
    while queue or active:
        for job,proc,log in active[:]:
            if proc.poll() is None:
                continue
            active.remove((job,proc,log))
            if not proc.returncode:
                continue
            pair,path,name,extra,attempt = job
            oom = any(mark in log.read_text(errors="replace").lower() for mark in OOM_MARKERS)
            if (oom or proc.returncode==-9) and attempt < 2:
                copies = max(1,copies-1)
                queue.append((pair,path,name,extra,attempt+1))
                print(f"Retrying {name}, concurrency reduced to {copies}",flush=True)
            else:
                errors.append((name,proc.returncode))
        free, used = gmem()
        peak_used = max(peak_used,used)
        if queue and len(active)<copies and free>=10000 and time.monotonic()>=next_admission and not errors:
            job = queue.popleft()
            pair,path,name,extra,attempt = job
            log = LOGS/f"{name}.try{attempt}.log"
            active.append((job,launch("eval",pair,path,log,extra),log))
            next_admission = time.monotonic()+8
            print(f"Started {name}; free VRAM prelaunch={free} MiB; cap={copies}",flush=True)
        if errors and not active:
            raise RuntimeError(f"Rollout workers failed: {errors}. See {LOGS}")
        if queue or active:
            time.sleep(2)
    return dict(worker_limit=copies, peak_memory_mib=peak_used)


def parity():
    results = ROOT/"conformance"
    solo, first, second = [results/part for part in ("serial","parallel-a","parallel-b")]
    args = ("--all-conditions", *(arg for item in QA_IDS for arg in ("--only",item)))
    for dest, pairs in ((solo,PAIRS),(first,PAIRS),(second,("pi-libero",))):
        for pair in pairs:
            for th in CONDS[1:]:
                target = dest/pair/"maps"/f"{th}.json"
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/pair/"maps"/f"{th}.json",target)
    for pair in PAIRS:
        run_one("eval",pair,solo,f"qa-serial-{pair}.log",args)
    qa_parallel = overlapped(
        [("pi-libero",first,"qa-pi-a",args),("gr00t-libero",first,"qa-gr",args),
         ("pi-libero",second,"qa-pi-b",args)],3,
    )
    rows = []
    for pair,dest in (("pi-libero",first),("gr00t-libero",first),("pi-libero",second)):
        for cond in CONDS:
            for key in QA_IDS:
                rel = Path(pair)/"eval"/cond/f"{key}.json"
                a = json.loads((solo/rel).read_text())
                b = json.loads((dest/rel).read_text())
                fields = ("steps","steps_env","calls","success","initial_state",
                          "instruction","initial_observation","action_trace_sha256","map_sha256")
                differences = [field for field in fields if a[field]!=b[field]]
                rows.append(dict(pair=pair,condition=cond,episode=key,parallel_run=dest.name,
                                 differences=differences, compared_fields=fields))
    passed = all(not row["differences"] for row in rows)
    artifact = dict(test="serial vs overlapping workers",passed=passed,checks=rows,
                    official_rollouts_exclude_conformance=True,**qa_parallel)
    atomic(ROOT/"parallel_conformance.json",artifact)
    print(f"Exact trace conformance: {sum(not r['differences'] for r in rows)}/{len(rows)}",flush=True)
    if not passed:
        print("Parallel output differs; falling back to serial success evaluations.",flush=True)
        return 1
    return qa_parallel["worker_limit"]


def wait_maps():
    while True:
        if all((ROOT/pair/"maps"/f"{th}.json").is_file() for pair in PAIRS for th in CONDS[1:]):
            if subprocess.run(["systemctl","--user","is-active","--quiet","threefloor-th5090-profile.service"]).returncode!=0:
                return
        elif subprocess.run(["systemctl","--user","is-active","--quiet","threefloor-th5090-profile.service"]).returncode!=0:
            raise RuntimeError("Threshold maps are missing and the profile service ended")
        time.sleep(8)


def main():
    LOGS.mkdir(exist_ok=True)
    wait_maps()
    done = ROOT/"parallel_conformance.json"
    if done.is_file():
        data = json.loads(done.read_text())
        cap = data["worker_limit"] if data["passed"] else 1
    else:
        cap = parity()
    previous = ROOT/"rollout_schedule.json"
    if not previous.is_file() or not all(
        len(list((ROOT/pair/"eval"/cond).glob("*.json")))==130 for pair in PAIRS for cond in CONDS
    ):
        jobs = [(pair,ROOT,f"rollouts-{pair}-shard-{i}",
                 ("--all-conditions","--shard",f"{i}/3"))
                for i in range(3) for pair in PAIRS]
        schedule = overlapped(jobs,cap)
        atomic(previous,schedule)
    else:
        print("All 1,040 additional rollout records are complete; resuming isolated timing.",flush=True)
    for pair in PAIRS:
        todo = [mode for mode in CONDS if not (ROOT/pair/"latency"/f"{mode}.json").is_file()]
        if todo:
            run_one("timing",pair,ROOT,f"timing-{pair}.log",("--condition",*todo))
        run_one("report",pair,ROOT,f"report-{pair}.log")
    atomic(ROOT/"5090-complete.json",{"pairs":PAIRS,"conditions":CONDS})


if __name__ == "__main__":
    main()
