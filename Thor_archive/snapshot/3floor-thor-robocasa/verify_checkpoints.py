"""Verify the exact checkpoint weights, configuration, tokenizer, and model code on disk."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for checkpoint in json.loads((root / "sources.json").read_text())["checkpoints"]:
    for entry in checkpoint["files"]:
        path = root / checkpoint["path"] / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise SystemExit(f"Missing or wrong-sized file: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise SystemExit(f"SHA-256 mismatch: {path}")
    print(checkpoint["repo"], checkpoint["revision"], len(checkpoint["files"]), "files verified")
