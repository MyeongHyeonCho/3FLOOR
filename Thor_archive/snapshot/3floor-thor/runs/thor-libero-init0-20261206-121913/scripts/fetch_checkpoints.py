#!/usr/bin/env python3
"""Resolve the pinned releases, download their files, and verify each payload."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download

root = Path(sys.argv[1])
log = Path(sys.argv[2])
snapshots = (
    ("lerobot/pi05_libero_finetuned", "7152f13e34c6c115d808aea0e5d08aca74eac14b",
     "cosine-pilot/pi05-libero/runtime/checkpoint", {
         "model.safetensors": "877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae",
     }),
    ("0xAnkitSingh/GR00T-N1.6-LIBERO", "d690a226ad06e81736786f56cf879d2ed1dd3f0f",
     "groot/n16/checkpoints/libero", {
         "model-00001-of-00002.safetensors": "9485595f1d670a7f1993c33b2c56b8b0a198aa3f36bf97b97f80ee3841c8f92b",
         "model-00002-of-00002.safetensors": "0b4bb656e342e4a4906482c353a3f735ebb41be2c4257ce58d0a169df05b7d0e",
     }),
)

def digest(path, algorithm, prefix=b""):
    value = hashlib.new(algorithm)
    value.update(prefix)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            value.update(chunk)
    return value.hexdigest()

def fetch(repo, rev, dest, entry):
    path = dest / entry.rfilename
    if not path.is_file() or path.stat().st_size != entry.size:
        path = Path(hf_hub_download(repo, entry.rfilename, revision=rev, local_dir=dest, token=False))
    if entry.lfs:
        algorithm = "sha256"
        actual = digest(path, algorithm)
        expected = entry.lfs.sha256
    else:
        algorithm = "git_blob_sha1"
        actual = digest(path, "sha1", f"blob {path.stat().st_size}\0".encode())
        expected = entry.blob_id
    if path.stat().st_size != entry.size or actual != expected:
        raise RuntimeError(f"{repo}@{rev} integrity mismatch for {entry.rfilename}")
    print(f"{repo}@{rev} {entry.rfilename}: OK", flush=True)
    return {"file": entry.rfilename, "bytes": entry.size, algorithm: actual}

api = HfApi(token=False)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    futures = {}
    for repo, rev, dest, required in snapshots:
        info = api.model_info(repo, revision=rev, files_metadata=True)
        if info.sha != rev:
            raise RuntimeError(f"Unexpected revision for {repo}: {info.sha}")
        metadata = {entry.rfilename: entry for entry in info.siblings}
        for filename, sha256 in required.items():
            if metadata[filename].lfs.sha256 != sha256:
                raise RuntimeError(f"Plan SHA-256 mismatch for {filename}")
        futures[repo] = (rev, [
            pool.submit(fetch, repo, rev, root / dest, entry) for entry in info.siblings
        ])
    verified = {repo: {"revision": rev, "files": [future.result() for future in pending]}
                for repo, (rev, pending) in futures.items()}

tokenizer = root / "cache/tokenizer/paligemma.model"
sha256 = digest(tokenizer, "sha256")
if sha256 != "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6":
    raise RuntimeError("PaliGemma tokenizer SHA-256 mismatch")
verified["tokenizer"] = {"file": str(tokenizer), "sha256": sha256}
temporary = log.with_suffix(".tmp")
temporary.write_text(json.dumps(verified, indent=2) + "\n")
temporary.replace(log)
