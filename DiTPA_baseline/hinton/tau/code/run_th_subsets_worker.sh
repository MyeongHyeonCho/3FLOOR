#!/usr/bin/env bash
# exp5 state-aware subset profile worker (th_subsets.py), same environment as run_th_worker.sh (pool.py sets CUDA_VISIBLE_DEVICES / MUJOCO_EGL_DEVICE_ID / caps).
#   run_th_subsets_worker.sh PAIR WORK
set -Eeuo pipefail
PAIR=$1; WORK=$2; shift 2
export TH_PROJECT=${ROBOCASA_ROOT}/th
export TH_ROBO_PY=${ROBOCASA_ROOT}/envs/sim310/bin/python
export TH_GR_PY=${ENV_ROOT}/groot/Isaac-GR00T-N1.5-source/.venv/bin/python
export TH_XR_PY=${ENV_ROOT}/groot/Isaac-GR00T/.venv/bin/python   # torch 2.9.0 / transformers 4.57.3 / flash-attn 2.8.3
export SIM_PYTHON=${ENV_ROOT}/lerobot_pi05_legacy/.venv/bin/python   # LIBERO (gr00t-libero)
export LIBERO_CONFIG_PATH=${ENV_ROOT}/.libero_pi05
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1
export HF_HOME="$TH_PROJECT/cache/hf" XDG_CACHE_HOME="$TH_PROJECT/cache/xdg" NUMBA_CACHE_DIR="$TH_PROJECT/cache/numba" TORCH_HOME="$TH_PROJECT/cache/torch"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=0 NO_ALBUMENTATIONS_UPDATE=1
case "$PAIR" in
  gr00t-*) PY=$TH_GR_PY; export PYTHONPATH="$TH_PROJECT/groot/n16/cache/overlay:$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16";;
  xiaomi-*) PY=$TH_XR_PY; export PYTHONPATH="";;
  *) echo "unknown pair $PAIR" >&2; exit 2;;
esac
exec "$PY" -u ${PROJECT_ROOT}/exp5_ditpa/th_subsets.py --pair "$PAIR" --work "$WORK" "$@"
