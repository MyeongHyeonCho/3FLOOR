rc_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
rc_conda=/data/calvin/wam_denoising_sweeps/conda/envs/cosmos-policy-robocasa-py310-cu128
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export HF_HOME="$rc_dir/cache/hf" NUMBA_CACHE_DIR="$rc_dir/cache/numba" XDG_CACHE_HOME="$rc_dir/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rc_sim() {
  LD_LIBRARY_PATH="$rc_conda/lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$rc_dir/cache/sim-overlay:$rc_dir/../xiaomi/sim-overlay:$rc_dir/upstream/external_dependencies/robocasa:$rc_dir/../xiaomi/robosuite-src" "$rc_conda/bin/python" -u "$@"
}
