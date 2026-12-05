#!/usr/bin/env bash
set -Eeuo pipefail
rc_path=$(cd "$(dirname "$0")" && pwd)
cd "$rc_path"
source ../groot/n16/environment.sh
export PYTHONUNBUFFERED=1
mark() { date --iso-8601=seconds | tr '\n' ' ' >results/queue_state; echo "$*" >>results/queue_state; }
trap 'mark "interrupted or failed: line $LINENO"; exit 1' ERR
wait_for_gpu() {
  mark "waiting for GPU memory ($1 MiB) for $2"
  while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if ((free_mib >= $1)); then break; fi
    sleep 10
  done
}
run_net() {
  local purpose=$1 need=$2
  shift 2
  while true; do
    wait_for_gpu "$need" "$purpose"
    mark "$purpose"
    local attempt
    attempt=$(mktemp logs/run-XXXXXXXX.log)
    if "$GROOT_PYTHON" -u run.py "$@" >"$attempt" 2>&1; then
      return 0
    fi
    if ! grep -qE 'torch.OutOfMemoryError|CUDA out of memory' "$attempt"; then
      tail -35 "$attempt" >&2
      return 1
    fi
    mark "VRAM shared; retrying $purpose from saved records"
    sleep 30
  done
}
while [[ $(find observations/calibration -name '*.npz' | wc -l) -lt 20 ]]; do sleep 5; done
# The Xiaomi rollout group starts multiple EGL contexts. Wait for those clients
# before loading a third full policy into this single GPU.
mark 'waiting for the Xiaomi seed-0 rollout group to release its GPU slot'
while [[ $(find ../xiaomi/runs/eval -name '*_0.json' | wc -l) -lt 144 ]]; do sleep 10; done
if [[ ! -f results/calibration/maps/M_40.json ]]; then
  run_net 'calibrating 10-step M40' 10500 calibrate --steps 10
fi
MPLCONFIGDIR="$rc_path/cache/mpl" "$GROOT_PYTHON" ../plot_map.py results/calibration/maps/M_40.json ../figures/groot16_robocasa_M40 --title 'GR00T N1.6 · RoboCasa Kitchen   |   10-step M_40 재사용 맵' --layers 32
while [[ $(find observations/heldout -name '*.npz' | wc -l) -lt 24 ]]; do sleep 5; done
run_net 'held-out 24 tasks' 9000 replay
run_net 'paired 24 tasks × base10, S6, M40, native4' 11500 rollout
run_net 'native four-step calibration' 10500 calibrate --steps 4
MPLCONFIGDIR="$rc_path/cache/mpl" "$GROOT_PYTHON" ../plot_map.py results/calibration/maps/N4_native_M_40.json ../figures/groot16_robocasa_native_M40 --title 'GR00T N1.6 · RoboCasa Kitchen   |   기본 4-step M_40 재사용 맵' --layers 32
run_net 'native paired arms' 11500 rollout --conditions S2 N4_native_M_40
run_net 'held-out all arms' 9000 replay --conditions base10 S6 M_40 native4 S2 N4_native_M_40
mark 'complete'
