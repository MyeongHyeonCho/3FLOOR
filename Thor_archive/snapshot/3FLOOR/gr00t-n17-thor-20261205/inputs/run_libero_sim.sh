#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(cd "$here/../../.." && pwd)"
sim_run="${LIBERO_EXISTING_RUN_DIR:-$workspace/codex_prompt/low_denoising_analysis_20260907_1450/20261005_022021-DiT4DiT-RoboCasa-GR1-LIBERO-Long-NFE-sweep}"
software_gl="${LIBERO_OSMESA_LIB_DIR:-$workspace/codex_prompt/dit4dit_gr1_profiling_20260908_103100/storage_data/env/sim-system-libs/usr/lib/aarch64-linux-gnu}"
libero_source="$sim_run/assets/LIBERO-8f1084e3132a39270c3a13ebe37270a43ece2a01"

case "${1:-}" in
    capture) script=capture_libero.py ;;
    pilot) script=libero_pilot_worker.py ;;
    *) printf 'Usage: bash %s {capture|pilot} <arguments>\n' "$0" >&2; exit 2 ;;
esac
shift

export PYTHONPATH="$sim_run:$libero_source"
export LIBERO_CONFIG_PATH="$sim_run/assets/libero_config"
export LD_LIBRARY_PATH="$software_gl${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=''
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=2
export NUMBA_DISABLE_JIT=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$sim_run/env/libero/bin/python" -u "$here/$script" "$@"
