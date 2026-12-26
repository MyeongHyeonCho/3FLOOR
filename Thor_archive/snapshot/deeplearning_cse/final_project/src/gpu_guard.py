"""Read-only GPU admission check. This module never imports a CUDA framework.

An idle utilization sample is insufficient: all non-desktop GPU processes must
exit. Previously seen PIDs remain blockers until the same process exits, even
if it temporarily drops its CUDA context. Existing work is never signalled.
"""
from __future__ import annotations

import json
import fcntl
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "environment/gpu_wait_state.json"
LOG = ROOT / "logs/gpu_admission.jsonl"
DESKTOP = {"/usr/lib/xorg/Xorg", "/usr/bin/gnome-shell"}


def process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat[stat.rfind(")") + 2:].split()
        if fields[0] == "Z":
            return None
        return fields[19]  # starttime (field 22)
    except (OSError, IndexError):
        return None


def snapshot():
    p = subprocess.run(["nvidia-smi", "-q", "-x"], text=True,
                       capture_output=True, timeout=20, check=True)
    xml = ET.fromstring(p.stdout)
    devices = []
    for gpu in xml.findall("gpu"):
        processes = []
        for proc in gpu.findall("processes/process_info"):
            d = {x.tag: x.text for x in proc}
            d["pid"] = int(d["pid"])
            d["starttime"] = process_identity(d["pid"])
            processes.append(d)
        devices.append({"name": gpu.findtext("product_name"),
                        "uuid": gpu.findtext("uuid"),
                        "temperature": gpu.findtext("temperature/gpu_temp"),
                        "power": gpu.findtext("gpu_power_readings/instant_power_draw"),
                        "utilization": gpu.findtext("utilization/gpu_util"),
                        "sm_clock": gpu.findtext("clocks/sm_clock"),
                        "graphics_clock": gpu.findtext("clocks/graphics_clock"),
                        "memory_clock": gpu.findtext("clocks/mem_clock"),
                        "processes": processes})
    if not devices:
        raise RuntimeError("nvidia-smi returned no GPU devices; admission fails closed")
    return {"time": datetime.now(timezone.utc).isoformat(),
            "driver": xml.findtext("driver_version"), "devices": devices}


def check(*, allow_pids=(), persist=True):
    STATE.parent.mkdir(parents=True,exist_ok=True)
    with STATE.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _check_locked(allow_pids=allow_pids,persist=persist)


def _check_locked(*, allow_pids=(), persist=True):
    snap = snapshot()
    allow = set(allow_pids)
    state = json.loads(STATE.read_text()) if STATE.exists() else {"tracked": {}}
    blockers = {}
    for gpu in snap["devices"]:
        for p in gpu["processes"]:
            if p["pid"] in allow or (p["type"] == "G" and p["process_name"] in DESKTOP):
                continue
            state["tracked"][str(p["pid"])] = p
            blockers[str(p["pid"])] = p
    for pid, p in state["tracked"].items():
        identity = process_identity(int(pid))
        if int(pid) not in allow and identity is not None and identity == p.get("starttime"):
            blockers[pid] = p
    state["tracked"] = blockers
    state["last_check"] = snap["time"]
    state["gpu_clear"] = not blockers
    if persist:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(STATE)
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({**snap, "blockers": list(blockers.values())}) + "\n")
    return list(blockers.values()), snap


def require_clear(*, allow_self=False):
    blockers, snap = check(allow_pids=[os.getpid()] if allow_self else [])
    if blockers:
        raise RuntimeError("GPU remains reserved for existing tasks: " +
                           ", ".join(str(x["pid"]) for x in blockers))
    return snap


def wait_until_clear(interval=30, consecutive=3):
    clear = 0
    while clear < consecutive:
        blockers, snap = check()
        clear = clear + 1 if not blockers else 0
        print(json.dumps({"time": snap["time"], "waiting_for": [x["pid"] for x in blockers],
                          "clear_checks": clear, "required": consecutive}), flush=True)
        if clear < consecutive:
            time.sleep(interval)
    return snap
