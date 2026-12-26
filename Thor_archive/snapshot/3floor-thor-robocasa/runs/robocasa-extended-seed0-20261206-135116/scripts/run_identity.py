"""Record Thor clock policy and stable experiment identity."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(os.environ["TH_OUT"])
mode = sys.argv[1]
if mode not in {"inspect", "fixed", "dynamic-approved"}:
    raise SystemExit("Unknown Thor clock policy")

def read_frequency(directory):
    return {path.name: int(path.read_text()) for path in sorted(directory.glob("*")) if path.name in {
        "min_freq", "max_freq", "scaling_min_freq", "scaling_max_freq",
    }}

devfreq = Path("/sys/class/devfreq")
freq = {name: read_frequency(devfreq / name) for name in ("gpu-gpc-0", "bwmgr")}
cpu = {path.name: read_frequency(path) for path in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*"))}
settings = {
    "power_mode": subprocess.check_output(["nvpmodel", "-q"], text=True).strip(),
    "device": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,pci.bus_id,driver_version",
                                       "--format=csv,noheader"], text=True).strip(),
    "clock_limits_hz": freq,
    "cpu_clock_limits_khz": cpu,
}
if mode == "inspect":
    print(json.dumps(settings, indent=2))
    raise SystemExit(0)
gpu_clock = freq["gpu-gpc-0"]
if mode == "fixed":
    if not gpu_clock or gpu_clock["min_freq"] != gpu_clock["max_freq"]:
        raise SystemExit("Formal measurement requires a fixed Thor GPU clock. The clock is still dynamic.")
settings["clock_policy"] = mode
for filename in (
    "source-revisions.txt", "input-verification.log", "code-sha256.txt", "checkpoint-verification.txt",
    "gr-packages.txt", "xr-packages.txt", "sim-packages.txt",
):
    settings.setdefault("provenance_sha256", {})[filename] = sha256((root / "logs" / filename).read_bytes()).hexdigest()
path = root / "logs" / "formal-run-settings.json"
if path.exists():
    prior = json.loads(path.read_text())
    if prior != settings:
        raise SystemExit("Resume settings differ from the formal run. Restore the recorded environment before resuming.")
else:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    temp.replace(path)
print(f"Verified {mode} clock policy and formal runtime: {path}")
