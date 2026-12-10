"""Unit claiming for pool workers (see pool.py)."""
import json
import os
from pathlib import Path


def units(work: Path):
    return sorted((work / "units").glob("*.json"))


def _claim_pid_dead(c: Path) -> bool:
    try:
        pid = int(c.read_text().split()[0])
    except (ValueError, IndexError, OSError):
        return False
    return not Path(f"/proc/{pid}").exists()


def claim_next(work: Path):
    """Return (unit_id, spec) of the next unclaimed, not-done unit, or None. A claim whose worker process is gone
    (crashed, or orphaned by a restarted pool) is taken over."""
    import fcntl
    lk = open(work / "claims" / ".lock", "w")
    fcntl.flock(lk, fcntl.LOCK_EX)
    try:
        return _claim_next(work)
    finally:
        lk.close()


def _claim_next(work: Path):
    for f in units(work):
        uid = f.stem
        if (work / "done" / uid).exists():
            continue
        c = work / "claims" / uid
        if c.exists() and _claim_pid_dead(c):
            c.unlink()
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{os.getpid()} {os.environ.get('EXP5_GPU', '?')}\n".encode())
        os.close(fd)
        if (work / "done" / uid).exists():  # finished between the check and the claim
            continue
        return uid, json.loads(f.read_text())
    return None


def finish(work: Path, uid: str):
    (work / "done" / uid).touch()


def write_units(work: Path, specs: dict):
    """specs: {unit_id: dict}. Keeps existing files (resume)."""
    for d in ("units", "claims", "done", "logs"):
        (work / d).mkdir(parents=True, exist_ok=True)
    for uid, spec in specs.items():
        p = work / "units" / f"{uid}.json"
        if not p.exists():
            p.write_text(json.dumps(spec))


# ---------------------------------------------------------------------------------------------- GPU admission
# Several exp5 pools run at once; each checks free memory before launching, so two pools can launch on the same GPU
# in the same instant and together exceed it (seen 05:52: OOM while loading). Workers therefore serialize their
# model loading per GPU with a file lock and re-check free memory under the lock. On a shortfall the worker exits
# with an "out of memory" message, which pool.py treats as OOM (backs off, lowers that GPU's worker limit, retries).
ADMIT_MARGIN_GIB = 6.0


def gpu_free_mib(g):
    import subprocess
    out = subprocess.check_output(["nvidia-smi", "-i", str(g), "--query-gpu=memory.free",
                                   "--format=csv,noheader,nounits"], text=True)
    return int(out.strip())


ADMIT_MARGIN_OWN_GIB = 2.0  # margin when only our own (capped) processes are on the GPU


def other_users_on_gpu(g):
    """Users other than us with compute processes on GPU g (nvidia-smi index)."""
    import getpass
    import subprocess
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(g), "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip()
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
    me, users = getpass.getuser(), set()
    for line in out.strip().splitlines():
        pid, u = (x.strip() for x in line.split(","))
        if u != uuid:
            continue
        try:
            owner = subprocess.check_output(["ps", "-o", "user=", "-p", pid], text=True).strip()
        except subprocess.CalledProcessError:
            continue
        if owner and owner != me:
            users.add(owner)
    return sorted(users)


def gpu_admission(need_gib):
    """Call before loading the model; keep the returned handle until the model is loaded, then admission_done()."""
    import fcntl
    import sys
    g = os.environ.get("EXP5_GPU")
    if g is None:
        return None
    f = open(Path(__file__).resolve().parent / "work" / f".gpu{g}.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    free = gpu_free_mib(g)
    others = other_users_on_gpu(g)
    margin = ADMIT_MARGIN_GIB if others else ADMIT_MARGIN_OWN_GIB
    if free < (need_gib + margin) * 1024:
        print(f"exp5 admission: GPU{g} free {free} MiB < need {need_gib} + {margin} GiB (other users' processes: "
              f"{others or 'none'}) -> out of memory (deferred, nothing allocated)", flush=True)
        f.close()
        sys.exit(3)
    print(f"exp5 admission: GPU{g} free {free} MiB, loading", flush=True)
    return f


def admission_done(f, settle_s=20):
    import time
    if f is not None:
        time.sleep(settle_s)  # let the first allocations settle before the next worker measures free memory
        f.close()
