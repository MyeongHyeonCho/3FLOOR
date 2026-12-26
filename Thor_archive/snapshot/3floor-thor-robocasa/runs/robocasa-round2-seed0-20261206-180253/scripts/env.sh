#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
export TH_OUT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TH_PROJECT="$(cd -- "$TH_OUT/../.." && pwd)"
export TH_REPO="$TH_PROJECT/references/pinned-3FLOOR"
export TH_MAP_SOURCE="$TH_REPO/Threshold_based/H100/success_rate"
export TH_EXTRA_MAP_SOURCE="$TH_PROJECT/references/653b1dfe5272f9d7570c3b81624e0fc8c929dbc0/Threshold_based/H100/additional_thresholds/round2"
export TH_CODE="$TH_OUT/code"
export TH_GR_PY="$HOME/3floor-thor/groot/n16/upstream/.venv/bin/python"
export TH_XR_PY="$TH_PROJECT/env-xr/bin/python"
export TH_ROBO_PY="$TH_PROJECT/env-robocasa/bin/python"
export TH_PLOT_PY="$TH_PROJECT/env-plot/bin/python"
export HF_HOME="$TH_PROJECT/cache/hf"
export XDG_CACHE_HOME="$TH_PROJECT/cache/xdg"
export TORCH_HOME="$TH_PROJECT/cache/torch"
export NUMBA_CACHE_DIR="$TH_PROJECT/cache/numba"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 EGL_DEVICE_ID=0
export CUDA_VISIBLE_DEVICES=0
export TH_ROBO_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export ROBO_GPU_LOCK="$HOME/3floor-thor/thor-gpu.lock"
export ROBOCASA_LOG_FILE="$TH_OUT/logs/robosuite.log"
unset PYTHONPATH

thor_py() (
    local pair="$1" policy_py lib_path
    shift
    case "$pair" in
        gr00t-robocasa)
            policy_py="$TH_GR_PY"
            export PYTHONPATH="$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16"
            ;;
        xiaomi-robocasa)
            policy_py="$TH_XR_PY"
            unset PYTHONPATH
            ;;
        *) return 2 ;;
    esac
    export PATH="$(dirname "$policy_py"):$PATH"
    source "$TH_PROJECT/groot/n16/upstream/scripts/activate_thor.sh" >&2
    lib_path="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | awk 'NF' | paste -sd: -)"
    export LD_LIBRARY_PATH="$HOME/3floor-thor/groot/n16/native-libs${lib_path:+:$lib_path}"
    exec "$policy_py" -u "$@"
)
