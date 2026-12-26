"""Check the pinned experiment inputs and prevent cross-environment resume."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


out, project = (Path(arg).resolve() for arg in sys.argv[1:3])
log = out / "logs"
fingerprint = log / "run-inputs.json"
pins = {
    Path(os.environ["TH_REPO"]): "f1ddc401a98c5bc8b90855e26cd4b1218d836bce",
    project / "groot/n16/upstream": "ead52833afbbf4243f8cd5e7664f48a94de03b19",
    project / "source/LIBERO": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
    Path(os.environ["TH_PI_PY"]).parent.parent.parent / "assets/source/lerobot":
        "cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29",
    Path(os.environ["TH_PI_PY"]).parent.parent.parent / "assets/source/transformers":
        "dcddb970176382c0fcf4521b0c0e6fc15894dfe0",
}
git = {}
for source, rev in pins.items():
    actual = command("git", "-C", str(source), "rev-parse", "HEAD")
    if rev != actual:
        raise RuntimeError(f"{source}: need {rev}, saw {actual}")
    diff = subprocess.check_output(("git", "-C", str(source), "diff", "HEAD", "--binary"))
    if diff and source != project / "groot/n16/upstream":
        raise RuntimeError(f"Unexpected tracked changes to {source}")
    git[str(source)] = {"revision": actual, "diff_sha256": hashlib.sha256(diff).hexdigest()}

maps = json.loads((out / "map-index.json").read_text())
if len(maps) != 22:
    raise RuntimeError("Expected 22 published map hashes")
for item, entry in maps.items():
    if sha256(out / item) != entry["sha256"] or sha256(Path(os.environ["TH_REPO"]) / entry["source"]) != entry["sha256"]:
        raise RuntimeError(f"Map differs from pinned source: {item}")

checkpoints = {
    "lerobot/pi05_libero_finetuned": (
        "7152f13e34c6c115d808aea0e5d08aca74eac14b",
        project / "cosine-pilot/pi05-libero/runtime/checkpoint",
    ),
    "0xAnkitSingh/GR00T-N1.6-LIBERO": (
        "d690a226ad06e81736786f56cf879d2ed1dd3f0f",
        project / "groot/n16/checkpoints/libero",
    ),
}
records = json.loads((log / "checkpoint-verification.json").read_text())
for name, (rev, folder) in checkpoints.items():
    snapshot = records[name]
    if snapshot["revision"] != rev:
        raise RuntimeError(f"Wrong checkpoint revision for {name}")
    for record in snapshot["files"]:
        path = folder / record["file"]
        if path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"Checkpoint file size changed: {path}")
        if "sha256" in record:
            actual = sha256(path)
            expected = record["sha256"]
        else:
            actual = hashlib.sha1(f"blob {record['bytes']}\0".encode() + path.read_bytes()).hexdigest()
            expected = record["git_blob_sha1"]
        if actual != expected:
            raise RuntimeError(f"Checkpoint file hash changed: {path}")
tokenizer = records["tokenizer"]
if sha256(Path(os.environ["TH_PI_TOKENIZER"])) != tokenizer["sha256"]:
    raise RuntimeError("Tokenizer SHA-256 changed")

source_files = [
    out / name for name in (
        "runner.py", "time_5090.py", "component/measure_component.py", "plan.json", "map-index.json",
        "scripts/env.sh",
    )
] + [
    project / name for name in (
        "source/3FLOOR/thor/pi05_reuse_map.py", "source/3FLOOR/thor/sample_obs.pt",
        "cache/libero-config/config.yaml", "cosine-pilot/pi05-libero/run.py",
        "groot/n16/execution.py", "groot/n16/reuse.py", "groot/n16/simulation.py", "groot/n16/sim_env.py",
        "groot/n16/measure_latency.py", "cosine_pilot.py",
    )
]
for variable in ("TH_PI_PY", "TH_GR_PY", "SIM_PYTHON"):
    interpreter = Path(os.environ[variable])
    source_files.append(interpreter.parent.parent / "pyvenv.cfg")
source_files.extend(sorted((project / "groot/n16/native-libs").glob("*.so.0")))
pi_site = Path(os.environ["TH_PI_PY"]).parent.parent / "lib/python3.10/site-packages"
source_files.extend(sorted(pi_site.glob("*.pth")))
settings = {
    "hostname": platform.node(),
    "kernel": platform.release(),
    "gpu": command("nvidia-smi", "--query-gpu=uuid,name,pci.bus_id,driver_version", "--format=csv,noheader"),
    "power_mode": command("nvpmodel", "-q"),
    "clock_limits_hz": {
        str(path): path.read_text().strip()
        for component in ("gpu-gpc-0", "bwmgr")
        for limit in ("min_freq", "max_freq")
        if (path := Path("/sys/class/devfreq") / component / limit).is_file()
    },
    "source_git": git,
    "source_files_sha256": {str(path): sha256(path) for path in source_files},
    "checkpoint_verification_sha256": sha256(log / "checkpoint-verification.json"),
    "runtime_packages_sha256": {
        name: sha256(log / f"{name}-packages.txt")
        for name in ("pi-libero", "gr00t-libero", "sim")
    },
}
if fingerprint.exists():
    prior = json.loads(fingerprint.read_text())
    if prior != settings:
        changes = ", ".join(sorted(k for k in settings if settings[k] != prior.get(k)))
        raise RuntimeError(f"Resume environment differs in {changes}; restore the original environment")
else:
    temp = fingerprint.with_suffix(".tmp")
    temp.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    temp.replace(fingerprint)
print(f"Verified 22 maps, 2 checkpoints, tokenizer, pinned source and hardware state: {fingerprint}")
