# Source in Bash after setting TH_GR_PY, TH_XR_PY, TH_ROBO_PY to the three absolute Python paths.
export TH_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TH_OUT="${TH_OUT:-$TH_PROJECT/th-cosine-native-results}"
: "${TH_GR_PY:?set absolute GR00T policy python}" "${TH_XR_PY:?set absolute Xiaomi policy python}" "${TH_ROBO_PY:?set absolute simulator python}"
export TH_GR_PY TH_XR_PY TH_ROBO_PY
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="$TH_PROJECT/cache/hf" XDG_CACHE_HOME="$TH_PROJECT/cache/xdg" NUMBA_CACHE_DIR="$TH_PROJECT/cache/numba" TORCH_HOME="$TH_PROJECT/cache/torch"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
mkdir -p "$TH_OUT" "$HF_HOME"
h100_run() {
  local phase=$1 pair=$2 py path
  shift 2
  case "$pair" in
    gr00t-robocasa) py="$TH_GR_PY"; path="$TH_PROJECT/groot/n16/cache/overlay:$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16";;
    xiaomi-robocasa) py="$TH_XR_PY"; path="";;
    *) echo "Unknown pair: $pair" >&2; return 2;;
  esac
  PYTHONPATH="$path" "$py" -u "$TH_PROJECT/runner.py" "$phase" --pair "$pair" --out "$TH_OUT" "$@"
}
