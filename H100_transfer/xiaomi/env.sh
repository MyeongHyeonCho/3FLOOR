XR_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export HF_HOME="$XR_ROOT/cache/hf" XDG_CACHE_HOME="$XR_ROOT/cache" NUMBA_CACHE_DIR="$XR_ROOT/cache/numba" TORCH_HOME="$XR_ROOT/cache/torch"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SWENV=/data/calvin/wam_denoising_sweeps/conda/envs
xr_server() { "$SWENV/xiaomi-server-py312/bin/python" -u "$@"; }
xr_sim() { PYTHONPATH="$XR_ROOT/sim-overlay:$XR_ROOT/sim-source:$XR_ROOT/robosuite-src" LD_LIBRARY_PATH="$SWENV/cosmos-policy-robocasa-py310-cu128/lib:${LD_LIBRARY_PATH:-}" "$SWENV/cosmos-policy-robocasa-py310-cu128/bin/python" -u "$@"; }
