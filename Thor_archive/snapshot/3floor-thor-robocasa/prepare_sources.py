"""Fetch pinned public source checkouts and apply the exact GR00T paired-noise patch."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def git(repo, *args, text=False):
    cmd = ["git", "-C", str(repo), *args]
    if text:
        return subprocess.check_output(cmd, text=True).strip()
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    subprocess.run(cmd, env=env, check=True)


def main(verify):
    for item in json.loads((ROOT/"sources.json").read_text())["sources"]:
        repo = ROOT/item["path"]
        if not (repo/".git").exists():
            if verify or (repo.is_dir() and any(repo.iterdir())):
                raise SystemExit(f"Expected a Git checkout at {repo}. Keep existing files and use an empty staging directory.")
            repo.mkdir(parents=True, exist_ok=True)
            git(repo, "init", "-q")
            git(repo, "remote", "add", "origin", item["url"])
            git(repo, "fetch", "--depth=1", "origin", item["revision"])
            git(repo, "checkout", "--detach", "-q", "FETCH_HEAD")
        if git(repo, "rev-parse", "HEAD", text=True) != item["revision"]:
            raise SystemExit(f"Expected {item['revision']} at {repo}; existing checkout kept.")
        patch = item.get("patch")
        if patch:
            target = repo/item["patch_target"]
            if sha256(target.read_bytes()).hexdigest() != item["patched_sha256"]:
                if verify:
                    raise SystemExit(f"Expected paired-noise patch at {target}")
                git(repo, "apply", "--check", str(ROOT/patch))
                git(repo, "apply", str(ROOT/patch))
                if sha256(target.read_bytes()).hexdigest() != item["patched_sha256"]:
                    raise SystemExit(f"Unexpected patched source at {target}")
        print(item["path"],item["revision"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read existing copies without fetching or patching")
    main(parser.parse_args().verify)
