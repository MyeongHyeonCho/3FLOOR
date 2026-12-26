"""Expose BC2's tied Qwen embedding under both expected safetensors keys."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile


EMBEDDING = "backbone.model.model.language_model.embed_tokens.weight"
HEAD = "backbone.model.lm_head.weight"
ALIAS_SHARD = "model-tied-lm-head.safetensors"


def read_header(stream):
    header_size, = struct.unpack("<Q", stream.read(8))
    return json.loads(stream.read(header_size)), 8 + header_size


def prepare(source, destination, qwen_config):
    config = json.loads(qwen_config.read_text())
    text_config = config["text_config"]
    if config.get("tie_word_embeddings") is not True or text_config.get("tie_word_embeddings") is not True:
        raise ValueError("Runtime alias requires the local Qwen config to declare tied embeddings")
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    names = index["weight_map"]
    if EMBEDDING not in names or HEAD in names:
        raise ValueError("BC2 source is expected to contain only the input embedding")
    source_shard = names[EMBEDDING]
    with tempfile.TemporaryDirectory(prefix="robocasa-runtime-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        for name in sorted(set(names.values()) | {
            "config.json", "processor_config.json", "statistics.json", "embodiment_id.json",
            "README.md", "training_summary.json", "REVISION",
        }):
            os.link(source / name, staging / name)

        embedding_hash = hashlib.sha256()
        alias_path = staging / ALIAS_SHARD
        with (source / source_shard).open("rb") as original, alias_path.open("wb") as copied:
            header, payload_start = read_header(original)
            embedding = header[EMBEDDING]
            expected_shape = [text_config["vocab_size"], text_config["hidden_size"]]
            if embedding["shape"] != expected_shape:
                raise ValueError(f"Embedding shape mismatch: {embedding['shape']} versus {expected_shape}")
            start, end = embedding["data_offsets"]
            size = end - start
            copied_header = json.dumps({
                "__metadata__": {"format": "pt"},
                HEAD: {"dtype": embedding["dtype"], "shape": expected_shape, "data_offsets": [0, size]},
            }, separators=(",", ":")).encode()
            copied_header += b" " * (-len(copied_header) % 8)
            copied.write(struct.pack("<Q", len(copied_header)))
            copied.write(copied_header)
            original.seek(payload_start + start)
            remaining = size
            while remaining:
                block = original.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise ValueError("Truncated source embedding")
                embedding_hash.update(block)
                copied.write(block)
                remaining -= len(block)

        names[HEAD] = ALIAS_SHARD
        index["metadata"]["total_size"] += size
        (staging / index_path.name).write_text(json.dumps(index, indent=2) + "\n")
        (staging / "runtime_compatibility.json").write_text(json.dumps({
            "source_checkpoint": str(source.resolve()),
            "source_repository": "RLobot-jun/gr00t-n1.7-robocasa-bc2-30k",
            "source_revision": (source / "REVISION").read_text().strip(),
            "tied_embeddings_config": str(qwen_config.resolve()),
            "source_tensor": EMBEDDING,
            "source_shard": source_shard,
            "runtime_alias": HEAD,
            "runtime_shard": ALIAS_SHARD,
            "tensor_shape": expected_shape,
            "tensor_dtype": embedding["dtype"],
            "tensor_bytes": size,
            "tensor_payload_sha256": embedding_hash.hexdigest(),
            "source_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        }, indent=2) + "\n")
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--qwen-config", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.qwen_config)
