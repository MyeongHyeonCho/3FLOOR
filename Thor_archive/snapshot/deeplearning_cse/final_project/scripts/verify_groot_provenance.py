#!/usr/bin/env python3
"""CPU-only source/weight verification; no torch or CUDA import."""
from __future__ import annotations
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
REVISION = "2fc962b973bccdd5d8ce4f67cc63b264d6886495"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(8 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()

info = HfApi().model_info("nvidia/GR00T-N1.7-3B", revision=REVISION, files_metadata=True)
remote = {f.rfilename:f for f in info.siblings}
files = []
for path in sorted((ROOT / "checkpoints/groot_n17").glob("*")):
    if not path.is_file():
        continue
    sha = digest(path)
    lfs = remote[path.name].lfs
    expected = getattr(lfs, "sha256", None) if lfs else None
    if expected and sha != expected:
        raise RuntimeError(f"HF LFS digest mismatch for {path.name}")
    files.append({"path":str(path.relative_to(ROOT)), "bytes":path.stat().st_size,
                  "sha256":sha, "official_lfs_sha256":expected,
                  "matches_official_lfs_sha256":sha == expected if expected else None})
    print(path.name, path.stat().st_size, "LFS verified" if expected else "local SHA256 recorded", flush=True)
result = {
    "source_repository":"https://github.com/NVIDIA/Isaac-GR00T",
    "source_revision":subprocess.check_output(["git","-C",str(ROOT / "vendor/Isaac-GR00T"),"rev-parse","HEAD"],text=True).strip(),
    "source_tracked_changes":subprocess.check_output(["git","-C",str(ROOT / "vendor/Isaac-GR00T"),"status","--short"],text=True).strip(),
    "checkpoint_repository":"nvidia/GR00T-N1.7-3B", "checkpoint_revision":info.sha,
    "backbone_repository":"nvidia/Cosmos-Reason2-2B", "backbone_revision":"9ce19a195e423419c349abfc86fd07178b230561",
    "backbone_config_sha256":digest(ROOT / "checkpoints/cosmos_reason2_processor/config.json"),
    "files":files, "python":sys.version,
    "effective_runtime":{k:metadata.version(k) for k in ["torch","torchvision","transformers","diffusers","numpy","albumentations","huggingface-hub","safetensors","tokenizers","dm-tree"]},
    "base_overlay_paths":(ROOT / "environment/groot/lib/python3.10/site-packages/base_runtime.pth").read_text().splitlines(),
    "validation":"Whole-file SHA256 of both checkpoint shards compared with official Hugging Face LFS object SHA256; no CUDA import or activity.",
}
(ROOT / "research/groot_source_provenance.json").write_text(json.dumps(result,indent=2))
