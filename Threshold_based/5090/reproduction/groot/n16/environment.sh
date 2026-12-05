ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$ROOT/cache/overlay:$ROOT/upstream:$ROOT"
export PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export HF_HOME="$ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export NUMBA_CACHE_DIR="$ROOT/cache/numba" XDG_CACHE_HOME="$ROOT/cache/xdg" TORCH_HOME="$ROOT/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" TRITON_CACHE_DIR="$ROOT/cache/triton" MPLCONFIGDIR="$ROOT/cache/matplotlib"
export LIBERO_CONFIG_PATH="$ROOT/cache/sim" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export GROOT_PYTHON=/data/calvin/wam_denoising_sweeps/envs/groot-n17-py312/bin/python
export SIM_PYTHON=/data/calvin/wam_denoising_sweeps/repos/Isaac-GR00T/gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python
export NO_ALBUMENTATIONS_UPDATE=1
