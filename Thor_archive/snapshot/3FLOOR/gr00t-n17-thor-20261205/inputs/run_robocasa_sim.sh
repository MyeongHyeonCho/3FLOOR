#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
workspace="$(cd "$root/../.." && pwd)"
catalog="$workspace/codex_prompt/low_denoising_analysis_20260907_1450/20261115_005146-cosmos-robocasa24-additional10-full32-nfe1/reproduction/experiment_config.py"
processor="$root/checkpoints/robocasa_24/processor_config.json"

case "${1:-}" in
    capture) script="$root/capture_robocasa_24.py" ;;
    pilot) script="$root/inputs/robocasa_pilot_worker.py" ;;
    *) printf 'Usage: bash %s {capture|pilot} <arguments>\n' "$0" >&2; exit 2 ;;
esac
shift

export PYNPUT_BACKEND=dummy MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$root:$root/vendor/robocasa_panda_sim"
export LD_LIBRARY_PATH="$root/vendor/osmesa/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
exec "$workspace/cosmos-policy-runtime/robocasa-venv-drifted-20260826T1650KST/bin/python" \
    -u "$script" --task-config "$catalog" --processor "$processor" "$@"
