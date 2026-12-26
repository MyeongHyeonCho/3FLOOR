"""Single GPU-idle rule shared by every exp2 stage (same thresholds as scripts/wait_idle_gpu.sh / run_ABC.sh).

Idle = utilization <= 10 % AND free memory >= MEM_MIN_MB, on N consecutive samples.
User decisions 2026-12-04 evening: GPU1 memory threshold 16 GB -> 10 GB (counting our own memory); GPU0 may be used
for accuracy / SR work (latency is Thor's job): on GPU0 only memory is checked (sbkim's jobs keep it at ~100 % util,
"좀 느려져도 돼"), and the job caps its torch allocator at EXP2_MEM_CAP_GIB (x2core.build_policy) so it cannot push
sbkim's processes out of memory. Env: EXP2_GPU (default 1), EXP2_MEM_MIN_MB (default 10000), EXP2_IGNORE_UTIL=1.
Two workers (one per GPU) split work units with claim files (claim()/release()).
Memory held by THIS process (an exp2 job between two work units) counts as free, and utilization is sampled while
this process does no GPU work, so a running exp2 job can re-check itself between units.
If not idle: append the reason to STATUS and re-check every 5 minutes. Other users' jobs are never touched.
Runtime policy file GATE_POLICY.json (read at every check, overrides the env): {"ignore_util": [gpu, ...],
"mem_min_mb": N}. 2026-12-05 ~19:50 (user): memory-only gate on BOTH GPUs (free incl. own >= 10 GB).

  python3 gpu_gate.py --wait  [--tag NAME]   # block until idle (bash stages)
  python3 gpu_gate.py --check                # print state, exit 0 if idle now
  from gpu_gate import wait_idle, gpu_state, latency_ok   (python stages, import without torch)
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import time
from pathlib import Path

GPU = int(os.environ.get("EXP2_GPU", "1"))  # nvidia-smi / CUDA PCI_BUS_ID index (1 = RTX PRO 5000, 0 = RTX PRO 6000 Max-Q)
UTIL_MAX = 10
MEM_MIN_MB = int(os.environ.get("EXP2_MEM_MIN_MB", "10000"))
IGNORE_UTIL = os.environ.get("EXP2_IGNORE_UTIL") == "1"
POLICY = Path(__file__).resolve().parent / "GATE_POLICY.json"


def policy() -> tuple[bool, int]:
    """(ignore_util, mem_min_mb) for this GPU: GATE_POLICY.json if present, else the env."""
    try:
        import json
        d = json.loads(POLICY.read_text())
        return GPU in d.get("ignore_util", []), int(d.get("mem_min_mb", MEM_MIN_MB))
    except (OSError, ValueError):
        return IGNORE_UTIL, MEM_MIN_MB
RECHECK_S = 300
HERE = Path(__file__).resolve().parent
STATUS = HERE / "STATUS"


def status(msg: str):
    line = f"[{dt.datetime.now():%m-%d %H:%M:%S}] [gpu{GPU}] {msg}"
    with open(STATUS, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def _smi(args):
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30).stdout


def gpu_state(gpu: int = GPU) -> dict:
    util, used, total, free = [int(x) for x in _smi(["-i", str(gpu), "--query-gpu=utilization.gpu,memory.used,memory.total,memory.free",
                                                      "--format=csv,noheader,nounits"]).strip().split(",")]
    bus = _smi(["-i", str(gpu), "--query-gpu=pci.bus_id", "--format=csv,noheader"]).strip()
    procs = []
    for line in _smi(["--query-compute-apps=gpu_bus_id,pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        b, pid, mem = [x.strip() for x in line.split(",")]
        if b.lower().endswith(bus.lower()[-12:]) or b == bus:
            try:
                user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
            except Exception:  # noqa: BLE001
                user = "?"
            procs.append({"pid": int(pid), "mem_mb": int(mem), "user": user})
    mine = sum(p["mem_mb"] for p in procs if p["pid"] == os.getpid())
    others = [p for p in procs if p["pid"] != os.getpid()]
    own_sm = _pmon_sm(gpu).get(os.getpid(), 0)
    return {"gpu": gpu, "util": util, "own_sm": own_sm, "util_excl_self": max(0, util - own_sm), "used_mb": used,
            "total_mb": total, "free_mb": free, "free_incl_self_mb": free + mine,
            "other_procs": others, "time": dt.datetime.now().isoformat(timespec="seconds")}


def _pmon_sm(gpu: int) -> dict:
    """Per-process SM % on the GPU (one pmon sample); {} if pmon is unavailable."""
    try:
        out = _smi(["pmon", "-i", str(gpu), "-c", "1", "-s", "u"])
    except Exception:  # noqa: BLE001
        return {}
    d = {}
    for line in out.splitlines():
        f = line.split()
        if line.startswith("#") or len(f) < 4 or not f[1].isdigit():
            continue
        d[int(f[1])] = int(f[3]) if f[3].isdigit() else 0
    return d


def is_idle(samples: int = 3, gap_s: float = 5.0, settle_s: float = 3.0) -> tuple[bool, dict]:
    """Utilization excludes this process (settle first, then subtract its own pmon SM %), so an exp2 job checking
    between two of its own work units sees only other users' load."""
    ign, mem_min = policy()
    if ign:  # memory-only gate: one sample is enough
        samples, settle_s = 1, 0.0
    time.sleep(settle_s)
    st = None
    for i in range(samples):
        st = gpu_state()
        if (not ign and st["util_excl_self"] > UTIL_MAX) or st["free_incl_self_mb"] < mem_min:
            return False, st
        if i + 1 < samples:
            time.sleep(gap_s)
    return True, st


def wait_idle(tag: str = "", samples: int = 3, gap_s: float = 5.0) -> dict:
    """Block until the GPU passes the gate. Returns the last state (store it with the results)."""
    waited = False
    while True:
        ok, st = is_idle(samples, gap_s)
        if ok:
            if waited:
                status(f"{tag}: GPU{GPU} idle again (util {st['util_excl_self']}% excl. self, free {st['free_incl_self_mb']} MB) -> resume")
            return st
        others = ", ".join(f"{p['user']}:{p['mem_mb']}MB" for p in st["other_procs"]) or "none"
        ign, mem_min = policy()
        crit = (f"memory-only gate: free {st['free_incl_self_mb']} MB < {mem_min}" if ign else
                f"util {st['util_excl_self']}% excl. self > {UTIL_MAX} or free {st['free_incl_self_mb']} MB < {mem_min}")
        status(f"{tag}: WAIT - GPU{GPU} not idle ({crit}); "
               f"other procs: {others}; re-check in {RECHECK_S // 60} min")
        waited = True
        time.sleep(RECHECK_S)


def claim(out: Path) -> bool:
    """Atomically take work unit `out` (a result file) for this process; False if it is done or another live worker
    holds it. A claim left by a dead worker is taken over."""
    out = Path(out)
    if out.exists():
        return False
    c = Path(str(out) + ".claim")
    for _ in range(2):
        try:
            fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} gpu{GPU}\n".encode())
            os.close(fd)
            if out.exists():  # finished between the two checks
                release(out)
                return False
            return True
        except FileExistsError:
            try:
                pid = int(c.read_text().split()[0])
                os.kill(pid, 0)
                return False  # live owner
            except (ProcessLookupError, ValueError, IndexError, FileNotFoundError):
                c.unlink(missing_ok=True)  # stale claim
            except PermissionError:
                return False
    return False


def taken(out: Path) -> bool:
    """Done, or held by a live worker (cheap pre-check before waiting on the gate; a dead worker's claim is not 'taken')."""
    out, c = Path(out), Path(str(out) + ".claim")
    if out.exists():
        return True
    try:
        os.kill(int(c.read_text().split()[0]), 0)
        return True
    except (FileNotFoundError, ProcessLookupError, ValueError, IndexError):
        return False
    except PermissionError:
        return True


def release(out: Path):
    Path(str(out) + ".claim").unlink(missing_ok=True)


def _other_sm(gpu: int = GPU) -> int:
    me = os.getpid()
    return max((v for p, v in _pmon_sm(gpu).items() if p != me), default=0)


def latency_ok(relaxed: bool = False, samples: int = 3, gap_s: float = 5.0) -> tuple[bool, dict]:
    """Strict (default): latency (ms) only when no other process is on GPU1.
    Relaxed (user decision 2026-12-04 14:50): other processes may be RESIDENT on GPU1 (memory only) if every one of them
    shows SM 0 % on `samples` pmon samples; each measured block is then guarded by OtherSMMonitor."""
    st = gpu_state()
    if not relaxed:
        return len(st["other_procs"]) == 0, st
    st["other_sm_max"] = 0
    for i in range(samples):
        m = _other_sm()
        st["other_sm_max"] = max(st["other_sm_max"], m)
        if m > 0:
            return False, st
        if i + 1 < samples:
            time.sleep(gap_s)
    return True, st


class OtherSMMonitor:
    """Background pmon sampler (`nvidia-smi pmon -c 1` every `period` s, ~2 Hz) recording the max SM % of OTHER
    processes on GPU1. window(t0, t1) = max over samples ending in [t0, first sample ending after t1]."""

    def __init__(self, gpu: int = GPU, period: float = 0.5):
        import threading
        self.gpu, self.samples, self.period = gpu, [], period
        self.lock, self.stop_ev = threading.Lock(), threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop_ev.is_set():
            m = _other_sm(self.gpu)
            with self.lock:
                self.samples = (self.samples + [(time.time(), m)])[-2000:]
            self.stop_ev.wait(self.period)

    def window(self, t0: float, t1: float, timeout: float = 15.0) -> tuple[int | None, int]:
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                after = [t for t, _ in self.samples if t > t1]
                if after:
                    sel = [m for t, m in self.samples if t0 <= t <= after[0]]
                    return max(sel), len(sel)
            time.sleep(0.2)
        return None, 0

    def close(self):
        self.stop_ev.set()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tag", default="bash")
    a = ap.parse_args()
    if a.wait:
        wait_idle(a.tag, samples=3, gap_s=20.0)  # stage start: 3 checks 20 s apart, as wait_idle_gpu.sh
    else:
        ok, st = is_idle()
        print(("IDLE " if ok else "BUSY ") + str(st))
        raise SystemExit(0 if ok else 1)
