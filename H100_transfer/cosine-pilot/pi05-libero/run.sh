#!/usr/bin/env bash
set -euo pipefail
pi_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root_dir=$(cd -- "$pi_dir/../.." && pwd)
source "$root_dir/groot/n16/environment.sh"
export PYTHONPATH="$pi_dir/runtime/lerobot/src:$pi_dir/runtime/transformers/src:$pi_dir/runtime/python:$PYTHONPATH"
export HF_HOME="$pi_dir/runtime/hf" TMPDIR="$pi_dir/runtime/tmp" PYTHONUNBUFFERED=1
exec "$GROOT_PYTHON" "$pi_dir/run.py"
