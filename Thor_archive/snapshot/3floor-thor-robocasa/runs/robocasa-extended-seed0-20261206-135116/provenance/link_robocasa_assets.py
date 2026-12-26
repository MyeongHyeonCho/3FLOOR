"""Link downloaded Kitchen assets into each exact RoboCasa checkout."""

import json
import os
from pathlib import Path
import subprocess
import sys


WORKSPACE = Path.home()
PROJECT = WORKSPACE / "3floor-thor-robocasa"
ASSETS = Path("robocasa/models/assets")
CHECKOUTS = {
    "gr00t-robocasa": (
        WORKSPACE / "3FLOOR/gr00t-n17-thor-20261205/vendor/robocasa_panda_sim",
        PROJECT / "groot16-robocasa/upstream/external_dependencies/robocasa",
        "d89d481ce9c76da7f179466981676e268aa842e5",
    ),
    "xiaomi-robocasa": (
        WORKSPACE / "codex_prompt/low_denoising_analysis_20260907_1450"
        / "20261001_031721-X-WAM-RoboCasa-NFE-sweep/sources/robocasa",
        PROJECT / "xiaomi/sim-source",
        "756598a5be52e052339bb2d957426e39015c2afb",
    ),
}
DOWNLOAD_DIRS = ("textures", "fixtures", "objects/objaverse", "generative_textures")


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", checkout, *args], text=True).strip()


def overlay(source, destination, links):
    for item in sorted(source.iterdir()):
        if item.name in {".DS_Store", "__MACOSX"}:
            continue
        target = destination / item.name
        if target.is_symlink():
            if target.resolve(strict=True) != item.resolve(strict=True):
                raise RuntimeError(f"Unexpected existing asset link: {target}")
            links.append({"path": str(target), "source": str(target.resolve(strict=True))})
        elif target.is_dir():
            overlay(item, target, links)
        elif not target.exists():
            dependency = item.resolve(strict=True)
            target.symlink_to(dependency, target_is_directory=dependency.is_dir())
            links.append({"path": str(target), "source": str(dependency)})


def file_count(directory):
    return sum(len(files) for _, _, files in os.walk(directory, followlinks=True))


def main(output):
    entries = {}
    for pair, (source, destination, commit) in CHECKOUTS.items():
        for checkout in (source, destination):
            if git(checkout, "rev-parse", "HEAD") != commit:
                raise RuntimeError(f"Incorrect RoboCasa source revision at {checkout}")
            if git(checkout, "status", "--short", "--untracked-files=no"):
                raise RuntimeError(f"RoboCasa checkout has modified tracked files: {checkout}")
        links = []
        overlay(source / ASSETS, destination / ASSETS, links)
        if git(destination, "status", "--short", "--untracked-files=no"):
            raise RuntimeError(f"Asset linking changed tracked source files in {destination}")
        counts = {name: file_count(destination / ASSETS / name) for name in DOWNLOAD_DIRS}
        if not all(counts.values()):
            raise RuntimeError(f"Incomplete Kitchen asset directories: {pair}: {counts}")
        entries[pair] = {
            "revision": commit,
            "checkout": str(destination),
            "prior_checkout": str(source),
            "file_counts": counts,
            "linked": links,
            "object_registry": "objaverse",
            "download_scope": "Pinned download_kitchen_assets excludes the unused objects/aigen_objs registry.",
        }
        print(pair, commit, len(links), counts, flush=True)
    output.write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
