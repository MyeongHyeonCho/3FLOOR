#!/usr/bin/env bash
set -eo pipefail
export TH_PROJECT=/data1/myeonghyeon_cho/3floor-eval
export TH_OUT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$TH_PROJECT/groot/n16/environment.sh"
operation="$1"
pair="$2"
shift 2
if [[ "$pair" == pi-libero ]]; then
  pi_dir="$TH_PROJECT/cosine-pilot/pi05-libero"
  export PYTHONPATH="$pi_dir/runtime/lerobot/src:$pi_dir/runtime/transformers/src:$pi_dir/runtime/python:$TH_PROJECT/source/3FLOOR/thor:$PYTHONPATH"
  export HF_HOME="$pi_dir/runtime/hf" TMPDIR="$pi_dir/runtime/tmp"
elif [[ "$pair" != gr00t-libero ]]; then
  exit 2
fi
if [[ "$operation" == timing ]]; then
  exec "$GROOT_PYTHON" -u "$TH_OUT/time_5090.py" --pair "$pair" --out "$TH_OUT" "$@"
fi
exec "$GROOT_PYTHON" -u "$TH_OUT/runner.py" "$operation" --pair "$pair" "$@"
