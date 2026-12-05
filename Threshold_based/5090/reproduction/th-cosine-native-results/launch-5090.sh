#!/usr/bin/env bash
set -eo pipefail
export TH_PROJECT=/data1/myeonghyeon_cho/3floor-eval
export TH_OUT="$TH_PROJECT/th-cosine-native-results"
source "$TH_PROJECT/groot/n16/environment.sh"
TH_PY="$GROOT_PYTHON"
pi_dir="$TH_PROJECT/cosine-pilot/pi05-libero"
TH_GR_PATH="$PYTHONPATH"
TH_PI_PATH="$pi_dir/runtime/lerobot/src:$pi_dir/runtime/transformers/src:$pi_dir/runtime/python:$TH_PROJECT/source/3FLOOR/thor:$TH_GR_PATH"
use_pair() {
  if [[ "$1" == pi-libero ]]; then
    export PYTHONPATH="$TH_PI_PATH" HF_HOME="$pi_dir/runtime/hf" TMPDIR="$pi_dir/runtime/tmp"
  else
    export PYTHONPATH="$TH_GR_PATH" HF_HOME="$TH_PROJECT/groot/n16/cache/huggingface"
    unset TMPDIR
  fi
}
phase="$1"
exec 9>"$TH_OUT/5090.lock"
flock -n 9
if [[ "$phase" == profile ]]; then
  "$TH_PY" "$TH_OUT/runner.py" plan > "$TH_OUT/plan.tmp"
  mv "$TH_OUT/plan.tmp" "$TH_OUT/plan.json"
  for pair in pi-libero gr00t-libero; do
    use_pair "$pair"
    "$TH_PY" -u "$TH_OUT/runner.py" profile --pair "$pair" --out "$TH_OUT"
    "$TH_PY" -u "$TH_OUT/runner.py" fit --pair "$pair" --out "$TH_OUT"
  done
else
  for pair in pi-libero gr00t-libero; do
    use_pair "$pair"
    for condition in dense th0.98 th0.96 th0.94; do
      "$TH_PY" -u "$TH_OUT/runner.py" eval --pair "$pair" --out "$TH_OUT" --condition "$condition"
    done
    "$TH_PY" -u "$TH_OUT/runner.py" report --pair "$pair" --out "$TH_OUT"
  done
fi
