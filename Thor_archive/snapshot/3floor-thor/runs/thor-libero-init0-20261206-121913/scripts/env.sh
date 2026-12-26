#!/usr/bin/env bash
export TH_OUT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TH_PROJECT="$(cd -- "$TH_OUT/../.." && pwd)"
export TH_REPO="$TH_PROJECT/source/3FLOOR-thor-src"
export TH_PI_PY="$HOME/3FLOOR/thor-e2e-20261205/.venv/bin/python"
export TH_GR_PY="$TH_PROJECT/groot/n16/upstream/.venv/bin/python"
export SIM_PYTHON="$TH_PROJECT/env-sim/bin/python"
export HF_HOME="$TH_PROJECT/cache/hf"
export TH_PI_TOKENIZER="$TH_PROJECT/cache/tokenizer/paligemma.model"
export LIBERO_CONFIG_PATH="$TH_PROJECT/cache/libero-config"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 EGL_DEVICE_ID=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0
unset PYTHONPATH

thor_py() (
    local pair="$1"
    shift
    local gr_root="$TH_PROJECT/groot/n16"
    case "$pair" in
        pi-libero)
            export PYTHONPATH="$TH_PROJECT/source/3FLOOR/thor:$gr_root"
            exec "$TH_PI_PY" -u "$@"
            ;;
        gr00t-libero)
            export PATH="$(dirname -- "$TH_GR_PY"):$PATH"
            source "$gr_root/upstream/scripts/activate_thor.sh" >&2
            local library_path
            library_path="$(tr ':' '\n' <<<"${LD_LIBRARY_PATH:-}" | awk 'NF' | paste -sd: -)"
            export LD_LIBRARY_PATH="$gr_root/native-libs${library_path:+:$library_path}"
            export PYTHONPATH="$gr_root/upstream:$gr_root"
            exec "$TH_GR_PY" -u "$@"
            ;;
        *) return 2 ;;
    esac
)
