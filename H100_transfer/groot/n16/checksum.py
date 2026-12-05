"""Verify the two fine-tuned N1.6 weight shards against the Hub LFS manifest."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root/"protocol.json").read_text())
report = {}
for name, expected in manifest["checkpoint_assets"].items():
    path = root/"checkpoints/libero"/name
    with path.open("rb") as file:
        sha = hashlib.file_digest(file, "sha256").hexdigest()
    if sha != expected["sha256"] or path.stat().st_size != expected["bytes"]:
        raise RuntimeError(f"Checkpoint integrity mismatch: {name}")
    report[name] = sha
(root/"results/checkpoint_sha256.json").write_text(json.dumps(report, indent=2)+"\n")
print("Validated",len(report),"checkpoint shards",flush=True)
