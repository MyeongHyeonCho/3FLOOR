"""Capture the pinned source revisions, local patches, and file hashes for this run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess


RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[1]
REFERENCE = PROJECT / "source/3FLOOR-thor-src"
PUBLIC = REFERENCE / "Threshold_based/5090"
PORT_BASE = PUBLIC / "additional_th084_th078/reproduction/th-cosine-5090-084-078"
PROVENANCE = RUN / "provenance"
GR = PROJECT / "groot/n16/upstream"
ARCHIVE = REFERENCE / "3FLOOR.tar.gz"
PI_SOURCES = Path.home() / "3FLOOR/thor-e2e-20261205/assets/source"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def source_diff(original, local, name):
    result = subprocess.run(
        ["diff", "-u", "--label", f"a/{name}", "--label", f"b/{name}", original, local],
        check=False,
        stdout=subprocess.PIPE,
    )
    if result.returncode > 1:
        raise subprocess.CalledProcessError(result.returncode, result.args)
    return result.stdout


def main():
    PROVENANCE.mkdir(exist_ok=True)
    repositories = {
        "3FLOOR-reference": (REFERENCE, "f1ddc401a98c5bc8b90855e26cd4b1218d836bce"),
        "Isaac-GR00T": (GR, "ead52833afbbf4243f8cd5e7664f48a94de03b19"),
        "LIBERO-assets": (PROJECT / "source/LIBERO", "8f1084e3132a39270c3a13ebe37270a43ece2a01"),
        "LeRobot": (PI_SOURCES / "lerobot", "cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29"),
        "transformers": (PI_SOURCES / "transformers", "dcddb970176382c0fcf4521b0c0e6fc15894dfe0"),
    }
    revisions = {
        "plan": {
            "commit": "1ac7f60c08c084202ed94debe6e1e63ace108266",
            "path": "Threshold_based/Thor_latency/README.md",
            "blob": "f5ed91025f2cd5294a57de8cf1aa22cb9a9ce7da",
        },
        "archive_sha256": "8b992ba842cfc0757d983a01cc03719d199f3b0710f2e33418abdeb6a78beff5",
        "repositories": {},
    }
    for name, (repo, expected) in repositories.items():
        commit = git(repo, "rev-parse", "HEAD").decode().strip()
        if commit != expected:
            raise ValueError(f"{name} commit differs from the plan: {commit}")
        patch = git(repo, "diff", "--binary", "--full-index", "HEAD")
        patch_name = f"{name}.patch" if patch else None
        if patch_name:
            (PROVENANCE / patch_name).write_bytes(patch)
        revisions["repositories"][name] = {
            "directory_relative_to_run": os.path.relpath(repo, RUN),
            "commit": commit,
            "tracked_status": git(repo, "status", "--porcelain", "--untracked-files=no").decode().splitlines(),
            "patch": patch_name,
            "patch_sha256": hashlib.sha256(patch).hexdigest() if patch else None,
        }
    (PROVENANCE / "source-revisions.json").write_text(json.dumps(revisions, indent=2) + "\n")

    ports = {
        name: (PORT_BASE / name, RUN / name)
        for name in ("runner.py", "time_5090.py", "component/measure_component.py")
    }
    pi = "cosine-pilot/pi05-libero/run.py"
    ports[pi] = (PUBLIC / "reproduction" / pi, PROJECT / pi)
    for name in ("execution.py", "reuse.py", "simulation.py", "sim_env.py", "measure_latency.py"):
        relative = f"groot/n16/{name}"
        ports[relative] = (PUBLIC / "reproduction" / relative, PROJECT / relative)
    (PROVENANCE / "runner-port.patch").write_bytes(
        b"".join(source_diff(original, local, name) for name, (original, local) in ports.items())
    )
    published_noise = PUBLIC / "reproduction/groot/n16/paired-noise.patch"
    (PROVENANCE / "paired-noise.published.patch").write_bytes(published_noise.read_bytes())

    files = {original for original, _ in ports.values()} | {local for _, local in ports.values()}
    files.update(
        [ARCHIVE, PROJECT / "cosine_pilot.py", PROJECT / "robocasa24.json",
         GR / "gr00t/model/gr00t_n1d6/gr00t_n1d6.py", GR / "scripts/activate_thor.sh",
         RUN / "expected_eval.json", RUN / "map-index.json", RUN / "plan.json"]
    )
    files.update(PROJECT.glob("source/3FLOOR/thor/*.py"))
    files.add(PROJECT / "source/3FLOOR/thor/sample_obs.pt")
    files.update(path for path in (RUN / "scripts").iterdir() if path.is_file())
    files.update(RUN.glob("*/maps/th*.json"))
    files.update(path for path in PROVENANCE.iterdir() if path.is_file() and not path.name.endswith(".sha256"))
    simulator_config = PROJECT / "cache/libero-config/config.yaml"
    if simulator_config.is_file():
        files.add(simulator_config)
    simulator_package = PROJECT / "env-sim/lib/python3.12/site-packages"
    simulator_log_module = simulator_package / "robosuite/utils/log_utils.py"
    simulator_log_baseline = Path.home() / ".cache/uv/archive-v0/EUFG3IWlPpFMp8V1/robosuite/utils/log_utils.py"
    if simulator_log_module.is_file() and simulator_log_baseline.is_file():
        files.update((simulator_log_baseline, simulator_log_module))
    for name in ("checkpoint-verification.json", "simulator-port-sha256.txt"):
        log = RUN / "logs" / name
        if log.is_file():
            files.add(log)
    with (PROVENANCE / "source-files.sha256").open("w", encoding="utf-8") as manifest:
        for path in sorted(files, key=lambda item: os.path.relpath(item, RUN)):
            with path.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest.write(f"{checksum}  {os.path.relpath(path, RUN)}\n")


if __name__ == "__main__":
    main()
