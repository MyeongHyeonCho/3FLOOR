#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/robocasa_24"

repo=https://huggingface.co/RLobot-jun/gr00t-n1.7-robocasa-bc2-30k/resolve
revision=f072a0da13692fe4b80ead524d742e142cafcdd6

fetch_metadata() {
    local remote="$1" hash="$2" file="${1##*/}"
    curl --fail --location --silent --show-error --retry 4 -o "$file.part" "$repo/$revision/$remote"
    test "$(git hash-object "$file.part")" = "$hash"
    mv "$file.part" "$file"
}

fetch_shard() {
    local file="$1" hash="$2"
    if [[ ! -f "$file" ]]; then
        curl --fail --location --silent --show-error --retry 5 --continue-at - -o "$file.part" "$repo/$revision/$file?download=true"
        printf '%s  %s\n' "$hash" "$file.part" | sha256sum --check
        mv "$file.part" "$file"
    else
        printf '%s  %s\n' "$hash" "$file" | sha256sum --check
    fi
}

fetch_metadata README.md e73bb56446ba6c2ba6392bcec1adbdc6f81d5390
fetch_metadata config.json 04e319eb3e32abb218a355a0c85ad48f72ba19d1
fetch_metadata model.safetensors.index.json 944b4c8bb57c0b58ec85a014de519abd90a96fa3
fetch_metadata training_summary.json 7367331fb58e5dbbeace2df912c8653d529aebd1
# Place the upstream processor files at the checkpoint root for Isaac-GR00T.
fetch_metadata processor/embodiment_id.json 799a3c9a8b4fdb5cc2848809282fb6b58b070034
fetch_metadata processor/processor_config.json c208ac94904ffa7da1fe85b00b4f78b67e85e083
fetch_metadata processor/statistics.json 70e07961925ab0ed47c045f08ca01d721d5f236b

fetch_shard model-00001-of-00002.safetensors 0c0d4edc8aa88363d4aa274d95271b500c25b1fa3bd97b5a00151a27065d8f0a &
first=$!
fetch_shard model-00002-of-00002.safetensors 8acd1b8add660c68e3883d97df1613bd00d018a2d8c6986750a4422a4a539537 &
second=$!
wait "$first"
wait "$second"
printf '%s\n' "$revision" > REVISION
