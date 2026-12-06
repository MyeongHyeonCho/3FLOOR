# Jetson Thor · RoboCasa Kitchen 24 cosine-threshold 지연시간 런북

Jetson Thor에서 GR00T N1.6과 Xiaomi-Robotics-1의 RoboCasa Kitchen 24 폐루프 롤아웃을 수행하고, dense에서 수집한 동일 입력으로 정책 E2E와 action Transformer 지연시간을 각각 측정한다. 실행 구조는 LIBERO용 Thor 런북을 따르고, 체크포인트·시뮬레이터·맵은 H100 RoboCasa 실험의 고정 입력을 사용한다. [LIBERO용 Thor 런북](README.md) · [H100 RoboCasa 성공률 자료](../H100/success_rate/) · [H100 추가 Th 맵](../H100/additional_thresholds/step_0.10/)

## 실행 행렬

| 모델 · 벤치마크 | 기본 denoising · action 층 | 조건 | 태스크 × 반복 × 조건 | 폐루프 평가 |
| --- | --- | --- | ---: | ---: |
| GR00T N1.6 · RoboCasa Kitchen 24 | 4스텝 · 32층 | `dense`, `th0.98`, `th0.96`, `th0.94`, `th0.92`, `th0.90`, `th0.88`, `th0.86`, `th0.82`, `th0.78`, `th0.68`, `th0.58` | 24 × 1 × 12 | 288 |
| Xiaomi-Robotics-1 · RoboCasa Kitchen 24 | 5스텝 · 36층 | `dense`, `th0.96`, `th0.94`, `th0.92`, `th0.90`, `th0.88`, `th0.86`, `th0.84`, `th0.82`, `th0.80`, `th0.76`, `th0.72`, `th0.62`, `th0.52` | 24 × 1 × 14 | 336 |
| **합계** | | | **24 × 1 × 26** | **624** |

- Dense 기준선 48회와 Th 맵 적용 576회를 실행한다. 직전 계획의 528회에 0.10 간격 추가 임계값 4개 × 24태스크로 **96회**가 추가된다. 태스크·모델·조건별 반복은 **환경 시드 0 한 번**이다. 태스크 순서와 horizon은 고정 `robocasa24.json`과 공개 H100 계획에서 대조한다.
- 각 모델의 dense에서 첫 관측 24개를 저장한다. 조건마다 같은 24개를 재생하므로 **E2E 624호출과 action Transformer 624호출**을 별도로 측정한다. 고정 입력 재생에는 저장된 관측을 사용한다. 워밍업은 조건·패스별 3호출로 총 156호출이며, 집계에서 제외한다.
- GR00T는 정책 호출당 환경 액션 8개와 `100000 × env_seed + 1000 × task_index + call_index`의 paired CPU 노이즈 시드를 유지한다. Xiaomi는 액션 10개와 요청 노이즈 시드 42를 유지한다. 인덱스는 0부터 센다.
- GR00T의 맵 재사용 셀은 Th 순으로 38·77·99·111·126·129·137·152·162·172·179/256개, Xiaomi는 33·46·63·86·105·135·144·151·162·173·185·205·231/360개다. 맵 24개와 셀 수를 두 H100 고정 입력의 `map-verification.json`에서 검증한다. step 0에서 각 분기를 계산하고, 표시된 칸에서는 호출 내 마지막 계산 출력을 현재 residual 경로에 공급한다. 각 정책 호출에서 캐시를 초기화한다.
- eager, BF16, batch 1로 실행한다. 환경 렌더링과 정책 전후처리는 각 모델의 고정 계약을 따른다.

## Thor 환경과 고정 입력 준비

기준 입력 커밋 `f1ddc401a98c5bc8b90855e26cd4b1218d836bce`에서 기존 맵 8개, 24태스크·horizon 정의, 정책·시뮬레이터 소스와 체크포인트 검증값을 가져온다. 세 차례에 걸쳐 추가한 맵 16개는 아래 `TH_EXTRA_REV` 커밋에서 가져온다. 두 맵 세트와 소스 아카이브의 SHA-256을 확인한다. CUDA와 EGL을 사용할 수 있는 Thor의 호스트 또는 같은 장비의 전용 ARM64 컨테이너에서 세 Python 환경을 준비한다. 아래 설치 예시는 Ubuntu 24.04와 CUDA 13.0용 고정 ARM64 스택을 기준으로 한다. 실제 호스트의 JetPack/L4T 및 CUDA toolkit 조합을 먼저 확인한다. [H100 부트스트랩](../H100/bootstrap/) · [기존 맵과 성공률 자료](../H100/success_rate/) · [추가 Th 맵](../H100/additional_thresholds/step_0.10/) · [NVIDIA Thor CUDA 설정](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_cuda.html)

### NVMe와 소스

`TH_DISK`를 Thor의 대용량 마운트에 맞게 지정한다. 중단 후에는 같은 `TH_OUT`을 지정한다.

```bash
set -euo pipefail
export TH_DISK="${TH_DISK:-/data1}"
export TH_REPO="${TH_REPO:-$TH_DISK/3FLOOR-thor-input}"
export TH_PROJECT="${TH_PROJECT:-$TH_DISK/3floor-thor-robocasa}"
export TH_OUT="${TH_OUT:-$TH_PROJECT/runs/robocasa-step010-seed0-$(date +%Y%m%d-%H%M%S)}"
export TH_DATA_REV=f1ddc401a98c5bc8b90855e26cd4b1218d836bce
export TH_EXTRA_REV=3fcfede8341a8c01b957addd3d16bbf7876b44d2
test "$(uname -m)" = aarch64
findmnt --target "$TH_DISK"
df -h "$TH_DISK"
mkdir -p "$TH_PROJECT" "$TH_OUT/logs"
export HF_HOME="$TH_PROJECT/cache/hf" XDG_CACHE_HOME="$TH_PROJECT/cache/xdg"
export TORCH_HOME="$TH_PROJECT/cache/torch" NUMBA_CACHE_DIR="$TH_PROJECT/cache/numba"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME/torch/kernels" "$NUMBA_CACHE_DIR"

if [[ ! -d "$TH_REPO/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/MyeongHyeonCho/3FLOOR.git "$TH_REPO"
fi
git -C "$TH_REPO" sparse-checkout set Threshold_based/H100/bootstrap Threshold_based/H100/success_rate
git -C "$TH_REPO" checkout --detach "$TH_DATA_REV"
export TH_BOOTSTRAP="$TH_REPO/Threshold_based/H100/bootstrap"
export TH_MAP_SOURCE="$TH_REPO/Threshold_based/H100/success_rate"
TH_EXTRA_ROOT="$TH_PROJECT/references/$TH_EXTRA_REV"
export TH_EXTRA_MAP_SOURCE="$TH_EXTRA_ROOT/Threshold_based/H100/additional_thresholds/step_0.10"

mkdir -p "$TH_EXTRA_ROOT"
if ! git -C "$TH_REPO" cat-file -e "${TH_EXTRA_REV}^{commit}" 2>/dev/null; then
  git -C "$TH_REPO" fetch --no-tags origin "$TH_EXTRA_REV"
fi
git -C "$TH_REPO" archive "$TH_EXTRA_REV" Threshold_based/H100/additional_thresholds/step_0.10 |
  tar -x -C "$TH_EXTRA_ROOT"

(cd "$TH_BOOTSTRAP" && sha256sum -c H100-adapters.tar.gz.sha256)
(cd "$TH_MAP_SOURCE" && sha256sum -c --quiet SHA256SUMS)
(cd "$TH_EXTRA_MAP_SOURCE" && sha256sum -c --quiet SHA256SUMS)
if [[ ! -f "$TH_PROJECT/SHA256SUMS" ]]; then
  tar -xzf "$TH_BOOTSTRAP/H100-adapters.tar.gz" -C "$TH_PROJECT"
fi
(cd "$TH_PROJECT" && sha256sum -c --quiet SHA256SUMS)
python3 "$TH_PROJECT/prepare_sources.py"
python3 "$TH_PROJECT/prepare_sources.py" --verify | tee "$TH_OUT/logs/source-revisions.txt"
printf 'base=%s\nadditional=%s\n' "$TH_DATA_REV" "$TH_EXTRA_REV" > "$TH_OUT/logs/input-commit.txt"

{
  date -Is
  uname -a
  cat /etc/os-release
  test ! -r /etc/nv_tegra_release || cat /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core nvidia-jetpack 2>/dev/null || true
  if [[ -r /proc/device-tree/model ]]; then tr -d '\000' < /proc/device-tree/model; echo; fi
  if command -v nvidia-smi >/dev/null; then nvidia-smi -q || true; fi
  if command -v nvpmodel >/dev/null; then nvpmodel -q --verbose || true; fi
  if command -v jetson_clocks >/dev/null; then jetson_clocks --show || true; fi
} > "$TH_OUT/logs/platform.txt"
```

### 정책 Python 환경

GR00T의 고정 소스에 포함된 Thor 설치 스크립트는 Python 3.12, CUDA 13.0, Torch 2.10.0, torchvision 0.25.0, transformers 4.51.3, FlashAttention 2.8.4를 사용한다. 호스트에서 실행하면 NVPL과 FFmpeg 개발 패키지를 설치한다. 설치 후에는 절대경로의 Python으로 실행한다. 이 체크아웃의 일반 루트 의존성으로 다시 동기화하면 Thor용 조합이 바뀔 수 있다. [고정 NVIDIA 설치 스크립트](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/scripts/deployment/thor/install_deps.sh) · [Thor PyTorch 호환표](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)

```bash
GROOT_THOR="$TH_PROJECT/groot/n16/upstream"
(
  cd "$GROOT_THOR"
  export UV_PROJECT_ENVIRONMENT="$TH_PROJECT/env-gr"
  bash scripts/deployment/thor/install_deps.sh
)
export PATH="$HOME/.local/bin:$PATH"
export TH_GR_PY="$TH_PROJECT/env-gr/bin/python"
```

Xiaomi는 별도 Python 3.12 환경에서 모델이 요구하는 transformers 4.57.1과 BF16을 고정한다. H100의 CUDA 12.8 환경을 이식하는 대신 같은 Thor용 ARM64 Torch·FlashAttention 계열을 사용한다. 아래는 NVIDIA Thor 잠금 파일의 ARM64 wheel URL과 해시를 그대로 사용하여 PyPI의 일반 CPU Torch 패키지가 선택되는 일을 막는다. Xiaomi의 Torch·FlashAttention 버전은 Thor 이식값으로 기록하고, 실제 추론과 재생 결과를 사전 점검한다. [Xiaomi 고정 배포 안내](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/docs/DEPLOYMENT.md) · [고정 Thor wheel 잠금](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/scripts/deployment/thor/uv.lock)

```bash
uv venv --python 3.12 "$TH_PROJECT/env-xr"
export TH_XR_PY="$TH_PROJECT/env-xr/bin/python"

"$TH_GR_PY" - "$GROOT_THOR/scripts/deployment/thor/uv.lock" \
  > "$TH_OUT/logs/xr-thor-wheels.txt" <<'PY'
import sys
import tomllib

names = {"torch", "torchvision", "flash-attn", "triton", "nvidia-cudnn-cu13", "nvidia-cudss-cu13"}
with open(sys.argv[1], "rb") as stream:
    lock = tomllib.load(stream)
selected = set()
for package in lock["package"]:
    name = package["name"]
    if name not in names:
        continue
    wheels = [wheel for wheel in package["wheels"] if "aarch64.whl" in wheel["url"]]
    if len(wheels) != 1:
        raise SystemExit(f"Unexpected ARM64 wheels for {name}")
    wheel = wheels[0]
    algorithm, checksum = wheel["hash"].split(":", 1)
    if algorithm != "sha256":
        raise SystemExit(f"Expected SHA-256 for {name}")
    print(f'{name} @ {wheel["url"]}#sha256={checksum}')
    selected.add(name)
if selected != names:
    raise SystemExit(f"Missing wheel pins: {names - selected}")
PY
uv pip install --python "$TH_XR_PY" -r "$TH_OUT/logs/xr-thor-wheels.txt" \
  'transformers==4.57.1' 'numpy==2.1.3' 'Pillow==11.3.0' 'safetensors==0.6.2'
```

### RoboCasa simulator Python과 에셋

시뮬레이터는 Python 3.10과 MuJoCo 3.2.6을 사용한다. H100에서 사용한 NumPy 1.23.5, Numba 0.56.4, llvmlite 0.39.1, SciPy 1.11.4에는 ARM64 Python 3.10 wheel이 있다. simulator의 Torch는 seed와 정책 전처리 텐서에 CPU로만 사용한다. 두 RoboCasa checkout과 robosuite 소스는 어댑터가 실행할 때 순서를 정해 `PYTHONPATH`로 전달한다. RoboCasa와 robosuite의 배포 메타데이터에는 서로 다른 MuJoCo 최소 버전이 들어 있으므로, 검증된 버전과 고정 소스를 아래처럼 따로 설치한다. [MuJoCo ARM64 wheel](https://pypi.org/project/mujoco/3.2.6/#files) · [Numba ARM64 wheel](https://pypi.org/project/numba/0.56.4/#files) · [RoboCasa 고정 소스](https://github.com/robocasa/robocasa/tree/756598a5be52e052339bb2d957426e39015c2afb)

```bash
uv venv --python 3.10 "$TH_PROJECT/env-robocasa"
export TH_ROBO_PY="$TH_PROJECT/env-robocasa/bin/python"
mkdir -p "$TH_PROJECT/xiaomi/sim-overlay" "$TH_PROJECT/groot16-robocasa/cache/sim-overlay"
uv pip install --python "$TH_ROBO_PY" \
  -r "$TH_PROJECT/environment/kitchen-sim-overlay.txt" \
  -r "$TH_PROJECT/environment/gr-sim-overlay.txt" \
  'torch==2.7.0' 'torchvision==0.22.0' 'transformers==4.57.1' 'mujoco==3.2.6' \
  'PyOpenGL==3.1.10' 'Pillow==12.0.0' 'PyYAML==6.0.3' 'lxml==6.1.2' \
  'imageio==2.37.2' 'imageio-ffmpeg==0.6.0' 'qpsolvers==4.8.2' \
  'termcolor==3.2.0' 'tyro==1.0.1' 'tqdm==4.67.1'

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export TH_ROBO_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
GR_CASA="$TH_PROJECT/groot16-robocasa/upstream/external_dependencies/robocasa"
XR_CASA="$TH_PROJECT/xiaomi/sim-source"
for casa in "$GR_CASA" "$XR_CASA"; do
  PYTHONPATH="$casa:$TH_PROJECT/xiaomi/robosuite-src" \
    "$TH_ROBO_PY" -m robocasa.scripts.download_kitchen_assets
done
```

에셋 다운로더의 확인 프롬프트에 응답한다. 두 Kitchen 소스의 에셋 폴더에서 메시와 텍스처가 실제로 열려야 한다. 기존 H100에서 에셋을 가져오려면 각 checkout의 `robocasa/models/assets/`에서 링크가 가리키는 파일까지 `rsync -aL`로 복사한 뒤 Thor checkout 전용 XML과 상충하는 소스 변경이 없는지 확인한다. 각 모형의 첫 reset에서 렌더링과 두 소스의 물리 상태를 별도로 검증한다. [Xiaomi RoboCasa 설치 안내](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa/README.md)

### 체크포인트, 맵 및 장비 사전 점검

`sources.json`의 두 체크포인트는 GR00T `nvidia/GR00T-N1.6-3B@d0814e7ecb19202e7c8468b46098b0b7ef3a6d61`, Xiaomi `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa@82b7c2210c1a39fca4a87e681cffbbed134ccde0`이다. 기존 스냅샷이 있으면 아래의 로컬 목적지 경로에 연결한다. 가중치 외에 config, tokenizer, processor와 모델 코드도 각각 검증한다. [GR00T 체크포인트](https://huggingface.co/nvidia/GR00T-N1.6-3B/tree/d0814e7ecb19202e7c8468b46098b0b7ef3a6d61) · [Xiaomi 체크포인트](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa/tree/82b7c2210c1a39fca4a87e681cffbbed134ccde0)

```bash
HF_HUB_OFFLINE=0 "$TH_XR_PY" - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["TH_PROJECT"])
for item in json.loads((root / "sources.json").read_text())["checkpoints"]:
    snapshot_download(repo_id=item["repo"], revision=item["revision"], local_dir=root / item["path"])
PY
python3 "$TH_PROJECT/verify_checkpoints.py" | tee "$TH_OUT/logs/checkpoint-verification.txt"

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=0

thor_py() (
  pair="$1"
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
    *) printf 'Unknown pair: %s\n' "$pair" >&2; return 2 ;;
  esac
  export PATH="$(dirname "$policy_py"):$PATH"
  source "$TH_PROJECT/groot/n16/upstream/scripts/activate_thor.sh" >&2
  exec "$policy_py" "$@"
)

for pair in gr00t-robocasa xiaomi-robocasa; do
  thor_py "$pair" - <<'PY' | tee "$TH_OUT/logs/$pair-thor-preflight.txt"
import sys
import torch
import torchvision
import transformers
from flash_attn import __version__, flash_attn_func

assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.cuda.get_device_capability(0) == (11, 0), torch.cuda.get_device_name(0)
a = torch.randn((1, 64, 4, 64), device="cuda", dtype=torch.bfloat16)
start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
out = flash_attn_func(a, a, a, dropout_p=0.0)
stop.record()
torch.cuda.synchronize()
assert out.shape == a.shape and torch.isfinite(out).all() and start.elapsed_time(stop) > 0
print(sys.version, torch.__version__, torchvision.__version__, torch.version.cuda,
      transformers.__version__, __version__, torch.cuda.get_device_properties(0))
PY
done
"$TH_ROBO_PY" - <<'PY' | tee "$TH_OUT/logs/robocasa-thor-preflight.txt"
import mujoco
import numba
import numpy
import scipy
from OpenGL import GL

context = mujoco.GLContext(64, 64)
try:
    context.make_current()
    vendor = GL.glGetString(GL.GL_VENDOR)
    assert vendor and b"NVIDIA" in vendor, vendor
    print(mujoco.__version__, numpy.__version__, scipy.__version__, numba.__version__, vendor)
finally:
    context.free()
PY
PYTHONPATH="$TH_PROJECT/xiaomi/sim-overlay:$TH_PROJECT/xiaomi/sim-source:$TH_PROJECT/xiaomi/robosuite-src" \
  "$TH_ROBO_PY" "$TH_PROJECT/xiaomi/smoke_sim.py" | tee "$TH_OUT/logs/xiaomi-egl-smoke.txt"
for policy_py in "$TH_GR_PY" "$TH_XR_PY" "$TH_ROBO_PY"; do
  uv pip freeze --python "$policy_py" > "$TH_OUT/logs/$(basename "$(dirname "$(dirname "$policy_py")")")-packages.txt"
done
```

실측 동안 전력 모드와 클록을 고정하고, 다른 GPU 작업을 종료한 상태에서 모델과 조건을 순차 실행한다. Thor는 CPU·GPU 공용 메모리를 쓰므로 GPU 메모리와 온도·클록을 함께 기록한다. 고정 wheel이 import돼도 BF16 FlashAttention 커널과 EGL reset에서 실패하면 해당 환경을 수정하고 사전 절차부터 다시 검증한다. 재현 자료에 실제 JetPack/L4T, 드라이버, Torch·CUDA·FlashAttention, MuJoCo, 렌더러 버전을 남긴다. [Thor GPU 아키텍처](https://developer.nvidia.com/cuda/gpus) · [Thor 전력과 온도 모니터링](https://docs.nvidia.com/jetson/archives/r38.4/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html)

## 실행 파일 추출

새 Thor 셸에서도 위 경로와 세 Python 절대경로를 같은 값으로 설정하고 `thor_py`를 정의한다. 이 문서 안의 네 코드를 `$TH_OUT/code`에 추출한다. 저장한 문서 사본을 이미 가지고 있다면 `TH_RUNBOOK`에 그 절대경로를 지정한다.

```bash
export TH_RUNBOOK="${TH_RUNBOOK:-$TH_OUT/RoboCasa24.md}"
export TH_CODE="$TH_OUT/code"
if [[ ! -s "$TH_RUNBOOK" ]]; then
  curl -fLsS \
    'https://raw.githubusercontent.com/MyeongHyeonCho/3FLOOR/main/Threshold_based/Thor_latency/RoboCasa24.md' \
    -o "$TH_RUNBOOK"
fi
mkdir -p "$TH_CODE"
python3 - "$TH_RUNBOOK" "$TH_CODE" <<'PY'
import re
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
expected = {"thor_robocasa.py", "gr_adapter.py", "xr_adapter.py", "plot_thor_robocasa.py"}
blocks = re.findall(r"^<!-- THOR FILE (\w+\.py) -->\n```python\n(.*?)^\`\`\`[ \t]*$",
                    source.read_text(encoding="utf-8"), re.M | re.S)
if len(blocks) != len(expected) or {name for name, _ in blocks} != expected:
    raise SystemExit("Expected four named Python blocks in the Thor runbook")
for name, code in blocks:
    compile(code, name, "exec")
    path = destination / name
    if path.exists() and path.read_text(encoding="utf-8") != code:
        raise SystemExit(f"Existing run code differs: {path}")
    path.write_text(code, encoding="utf-8")
PY
(
  cd "$TH_CODE"
  sha256sum thor_robocasa.py gr_adapter.py xr_adapter.py plot_thor_robocasa.py
) > "$TH_OUT/logs/code-sha256.txt"
sha256sum "$TH_RUNBOOK" > "$TH_OUT/logs/runbook-sha256.txt"
thor_py gr00t-robocasa "$TH_CODE/thor_robocasa.py" prepare \
  --out "$TH_OUT" --reference "$TH_MAP_SOURCE" --additional-reference "$TH_EXTRA_MAP_SOURCE"
```

`prepare`는 두 H100 계획의 seed 0 태스크를 대조하고 원본 맵 SHA와 추가 실행 순서를 검증한다. 확장 전 런북의 출력과 코드가 이미 있으면 새 `TH_OUT`을 사용한다. 예상 출력은 `624 rollouts, 48 saved observations, 624 E2E samples, 624 action samples`다.

## 폐루프 롤아웃 624회

두 모델에서 처음에는 dense의 한 키로 실제 카메라·상태·액션을 검증한다. 이 완료 레코드는 같은 정식 출력에 저장하고 전체 순회에서 건너뛰므로, 정상 실행에서 스모크용 롤아웃이 별도로 더해지지 않는다. 성공 여부는 기술적 완료를 판단하는 기준과 분리한다.

기존 조건을 진행한 뒤 추가 조건 16개를 모델 교대로 실행한다. 첫 번째 순서는 GR00T 0.92 → Xiaomi 0.86 → GR00T 0.90 → Xiaomi 0.84 → GR00T 0.88 → Xiaomi 0.82 → GR00T 0.86 → Xiaomi 0.80이다. 두 번째 순서는 GR00T 0.82 → Xiaomi 0.76 → GR00T 0.78 → Xiaomi 0.72다. 이번 0.10 간격 추가 조건 순서는 GR00T 0.68 → Xiaomi 0.62 → GR00T 0.58 → Xiaomi 0.52다. 각 조건의 24개 태스크를 마친 뒤 다음 조건으로 넘어간다. 동일한 순서를 두 고정 입력 재생 패스에도 적용한다.

```bash
thor_phase() {
  local phase="$1" pair condition added_order
  added_order="$(python3 - "$TH_OUT/additional-schedule.json" <<'PY'
import json
import sys
from pathlib import Path

for arm in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")):
    print(arm["pair"], arm["condition"])
PY
)"
  thor_py gr00t-robocasa "$TH_CODE/thor_robocasa.py" "$phase" --out "$TH_OUT" \
    --pair gr00t-robocasa --condition dense --condition th0.98 --condition th0.96 --condition th0.94 \
    2>&1 | tee -a "$TH_OUT/logs/gr00t-robocasa-$phase.log"
  thor_py xiaomi-robocasa "$TH_CODE/thor_robocasa.py" "$phase" --out "$TH_OUT" \
    --pair xiaomi-robocasa --condition dense --condition th0.96 --condition th0.94 \
    --condition th0.92 --condition th0.90 --condition th0.88 \
    2>&1 | tee -a "$TH_OUT/logs/xiaomi-robocasa-$phase.log"
  while read -r pair condition; do
    thor_py "$pair" "$TH_CODE/thor_robocasa.py" "$phase" --out "$TH_OUT" \
      --pair "$pair" --condition "$condition" \
      2>&1 | tee -a "$TH_OUT/logs/$pair-$phase.log"
  done <<< "$added_order"
}

for pair in gr00t-robocasa xiaomi-robocasa; do
  thor_py "$pair" "$TH_CODE/thor_robocasa.py" rollout --out "$TH_OUT" --pair "$pair" \
    --condition dense --only PnPCounterToCab_s000 \
    2>&1 | tee -a "$TH_OUT/logs/$pair-rollout.log"
done
thor_phase rollout
```

Dense에서 정책으로 들어가는 첫 관측을 `<pair>/latency_inputs/<episode_id>.npz`로 저장한다. GR00T는 raw 카메라·proprio·지시문을, Xiaomi는 원본 crop 경로를 통과한 카메라 3대와 raw proprio·지시문을 저장한다. Xiaomi의 관측 해시에는 원본 평가기의 crop 전 RGB와 상태가 들어가며, 저장 NPZ는 별도 SHA로 고정한다. 각 폐루프 레코드는 초기 물리 상태, 지시문, 첫 관측과 첫 액션 해시, 성공 여부, 환경 스텝과 정책 호출 수를 남긴다.

## 고정 입력 지연시간

모델·조건별로 dense의 **같은 24개 입력**과 첫 정책 호출의 노이즈 시드를 사용한다. 워밍업에 첫 입력을 3회 사용한 다음 24개를 계획 순서대로 한 번씩 측정한다. 두 패스는 별개 프로세스로 실행한다.

| 패스 | 시작과 끝 | 포함 범위 |
| --- | --- | --- |
| 정책 E2E | 입력을 읽어 둔 뒤 CUDA 동기화 → `perf_counter_ns()` 시작 → CPU 액션 반환과 CUDA 동기화 | GR00T의 nested 관측 처리·정책 전후처리, Xiaomi 공식 EvalClient의 관측·프롬프트 변환·전처리·BF16 모델 호출·액션 디코딩 |
| GR00T action Transformer | `policy.model.action_head.model`의 각 forward 전후 CUDA 이벤트 4쌍 | timestep 처리와 action DiT 32층의 원래 forward |
| Xiaomi action Transformer | `model.dit`의 각 forward 전후 CUDA 이벤트 5쌍 | Xiaomi action DiT 36층의 원래 forward |

E2E 파일 읽기, 환경 reset·렌더링·stepping 및 IPC는 타이머 밖에 둔다. Xiaomi 재생은 공식 EvalClient와 동일한 모델 입출력 변환으로 한 프로세스에서 처리한다. Component 이벤트는 각 forward가 사용하는 CUDA 스트림에 기록하고, 정책 호출이 끝난 뒤 한 번 동기화해 스텝별 시간을 읽는다. 스텝별 시간을 합친 24개의 정책 호출로 action P50·P90을 구한다.

```bash
thor_phase e2e
thor_phase component
thor_py gr00t-robocasa "$TH_CODE/thor_robocasa.py" report --out "$TH_OUT" \
  2>&1 | tee "$TH_OUT/logs/report.log"
```

이어 실행할 때 같은 `TH_OUT`을 사용한다. 이미 검증된 롤아웃과 패스별 조건 JSON은 건너뛴다. 예를 들어 Xiaomi의 E2E 두 조건만 재개하려면 `e2e --out "$TH_OUT" --pair xiaomi-robocasa --condition th0.90 --condition th0.88`을 전달한다. 전력 모드나 소프트웨어·드라이버가 바뀌면 별도 `TH_OUT`을 사용한다.

## 완료 확인과 CoCo Style 플롯

- 폐루프 JSON 624개, dense NPZ 48개, E2E 조건 JSON 26개 × 24표본, action Transformer 조건 JSON 26개 × 24표본이다.
- 짝지은 태스크의 물리 상태와 지시문이 일치해야 한다. 초기 RGB 해시 차이는 집계에 따로 기록한다. 원래 롤아웃과 dense 관측의 해시가 같은 경우 첫 액션과 재생 액션도 검증한다.
- E2E·action 두 패스에서 입력 manifest, 시드와 액션 해시가 같아야 한다. 기록한 맵 SHA, 하드웨어·런타임, 3회 워밍업, step별 양의 시간과 step 합계를 검증한다.
- `summary.csv`는 26행으로 모델·조건별 성공 수/24, E2E 및 action P50·P90, dense 대비 배속과 감소율을 담는다. `paired_task_latency.csv`는 624행, `component_by_step.csv`는 118행이다.
- `logs/`에 platform, package freeze, 체크포인트·코드 SHA, 전력·온도·클록을 보존한다. Jetson에서 `tegrastats`를 실행할 수 있으면 실측 중 별도 셸에서 GPU 사용량과 온도 기록을 남긴다. 각 모델은 같은 Thor 장비, 전력 모드와 소프트웨어 환경에서 모든 조건을 순서대로 측정한다.

```bash
uv venv --python 3.12 "$TH_PROJECT/env-plot"
TH_PLOT_PY="$TH_PROJECT/env-plot/bin/python"
uv pip install --python "$TH_PLOT_PY" 'matplotlib==3.10.8'
"$TH_PLOT_PY" "$TH_CODE/plot_thor_robocasa.py" --out "$TH_OUT" \
  --style "$TH_MAP_SOURCE/plot_h100.py"
```

플롯은 E2E P50·P90, action Transformer P50·P90, 각 구간의 dense 대비 P50 배속을 CoCo Style v1.6 PDF·PNG로 저장한다. `figures/figure_generation_report.json`에 실제 렌더링 글꼴과 사용한 집계 CSV 해시가 남는다.

## 부록 · 실행 코드


### 공통 실행기와 집계

<!-- THOR FILE thor_robocasa.py -->
```python
"""Closed-loop evaluation and fixed-input timing for the two RoboCasa policies."""
import argparse
from contextlib import ExitStack
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np

PAIRS = ("gr00t-robocasa", "xiaomi-robocasa")
WARMUPS = 3
SEED = 0
ADDITIONAL_THRESHOLDS = {
    "gr00t-robocasa": ("0.92", "0.90", "0.88", "0.86", "0.82", "0.78", "0.68", "0.58"),
    "xiaomi-robocasa": ("0.86", "0.84", "0.82", "0.80", "0.76", "0.72", "0.62", "0.52"),
}
ADDITIONAL_SCHEDULE = [
    {"pair": pair, "condition": f"th{threshold}"}
    for group in zip(*(ADDITIONAL_THRESHOLDS[pair] for pair in PAIRS), strict=True)
    for pair, threshold in zip(PAIRS, group, strict=True)
]
REFERENCE_MAP_COUNTS = {
    "gr00t-robocasa": (38, 77, 99, 111, 126, 129, 137, 152, 162, 172, 179),
    "xiaomi-robocasa": (33, 46, 63, 86, 105, 135, 144, 151, 162, 173, 185, 205, 231),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def action_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text())


def planned(core):
    return {
        pair: {
            "thresholds": list(core.SPECS[pair][2]),
            "eval": [job for job in core.jobs(pair, False) if job["seed"] == SEED],
        }
        for pair in PAIRS
    }


def conditions(spec):
    return ("dense", *(f"th{value}" for value in spec["thresholds"]))


def keep_json(core, path, value):
    if path.exists():
        require(read(path) == value, f"Frozen run data changed at {path}")
    else:
        core.save(path, value)


def prepare(core, out, reference, additional_reference):
    manifest = planned(core)
    index = {}
    base_verification = read(reference / "map-verification.json")
    base_plan = read(reference / "plan.json")
    additional_verification = read(additional_reference / "map-verification.json")
    additional_plan = read(additional_reference / "plan.json")
    schedule = read(additional_reference / "additional-schedule.json")
    require(schedule == ADDITIONAL_SCHEDULE, "The additional condition order differs from the runbook")
    for pair, spec in manifest.items():
        extra = ADDITIONAL_THRESHOLDS[pair]
        require(len(spec["eval"]) == 24, f"Expected 24 evaluation keys for {pair}")
        require(spec["thresholds"] == base_plan[pair]["thresholds"] + list(extra)
                and spec["thresholds"] == additional_plan[pair]["thresholds"], f"Thresholds differ for {pair}")
        require(all(spec["eval"] == [j for j in p[pair]["eval"] if j["seed"] == SEED]
                    for p in (base_plan, additional_plan)), f"Task order or horizon differs for {pair}")
        base_entries = base_verification[pair]["maps"]
        new_entries = additional_verification[pair]["maps"]
        require([row["condition"] for row in new_entries] == [f"th{threshold}" for threshold in extra],
                f"Additional map names differ for {pair}")
        entries = base_entries + new_entries
        require(tuple(row["reuse_cells"] for row in entries) == REFERENCE_MAP_COUNTS[pair],
                f"Wrong H100 map set for {pair}")
        for mode, row in zip(conditions(spec)[1:], entries, strict=True):
            rel = Path(pair) / "maps" / f"{mode}.json"
            origin = (additional_reference if mode[2:] in extra else reference) / rel
            require(row["condition"] == mode and sha(origin) == row["sha256"],
                    f"H100 map hash mismatch at {origin}")
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_suffix(".tmp")
                shutil.copyfile(origin, temporary)
                temporary.replace(target)
            require(sha(target) == row["sha256"], f"Staged map hash mismatch at {rel}")
            plan, checksum = core.static_map(pair, out / pair, mode)
            require(read(target)["threshold"] == mode[2:] and checksum == row["sha256"]
                    and len(plan) == row["reuse_cells"], f"Wrong staged map at {target}")
            index[str(rel)] = row
    require(len(index) == 24 and sum(len(conditions(s)) * len(s["eval"]) for s in manifest.values()) == 624,
            "Unexpected experiment size")
    keep_json(core, out / "plan.json", manifest)
    keep_json(core, out / "map-index.json", index)
    keep_json(core, out / "additional-schedule.json", schedule)
    print("624 rollouts, 48 saved observations, 624 E2E samples, 624 action samples")


def verified_plan(core, out):
    manifest = read(out / "plan.json")
    require(manifest == planned(core), "The frozen plan differs from the bootstrap task manifest")
    return manifest


def load_map(core, out, pair, mode):
    plan, checksum = core.static_map(pair, out / pair, mode)
    if mode != "dense":
        relative = Path(pair) / "maps" / f"{mode}.json"
        data = read(out / relative)
        source = read(out / "map-index.json")[str(relative)]
        require(data["threshold"] == mode[2:] and checksum == source["sha256"]
                and len(plan) == source["reuse_cells"], f"Wrong map at {relative}")
    return plan, checksum


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def device_info(torch, pair):
    import transformers
    import flash_attn

    p = torch.cuda.get_device_properties(0)
    if platform.machine() != "aarch64":
        raise RuntimeError("Use the Thor ARM64 host or an ARM64 container with access to its GPU")
    return dict(
        pair=pair, hostname=platform.node(), arch=platform.machine(), gpu=p.name,
        gpu_uuid=str(getattr(p, "uuid", "") or ""), capability=list(torch.cuda.get_device_capability(0)),
        memory_bytes=p.total_memory, torch_version=torch.__version__, cuda_version=torch.version.cuda,
        transformers_version=transformers.__version__, flash_attn_version=flash_attn.__version__,
    )


def validate_episode(row, job, mode, checksum, steps, device):
    require((row["job"], row["condition"], row["map_sha256"], row["steps"], row["device"])
            == (job, mode, checksum, steps, device), f"Episode identity differs: {mode}/{job['id']}")
    require(type(row["success"]) is bool and 0 < row["steps_env"] <= job["cap"] and row["calls"] > 0,
            f"Invalid completion: {mode}/{job['id']}")
    require(all(row.get(key) for key in ("initial_state", "initial_observation", "instruction", "first_action_sha256")),
            f"Missing pairing metadata: {mode}/{job['id']}")


def rollout(core, adapter, out, pair, mode, jobs, device):
    plan, checksum = load_map(core, out, pair, mode)
    adapter.configure(plan)
    base = out / pair
    for job in jobs:
        key = job["id"]
        target = base / "eval" / mode / f"{key}.json"
        snapshot = base / "latency_inputs" / f"{key}.npz" if mode == "dense" else None
        if target.exists():
            saved = read(target)
            validate_episode(saved, job, mode, checksum, core.SPECS[pair][0], device)
            if snapshot is not None:
                require(snapshot.is_file() and sha(snapshot) == saved["snapshot_sha256"],
                        f"Dense snapshot hash differs: {key}")
            continue

        temporary = None
        if snapshot is not None:
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            temporary = snapshot.with_name(f"{snapshot.stem}.partial.npz")
        row = adapter.rollout(job, mode, temporary)
        row.update(job=job, condition=mode, map_sha256=checksum,
                   steps=core.SPECS[pair][0], device=device, noise_seed=adapter.noise_seed(job))
        if snapshot is not None:
            temporary.replace(snapshot)
            row["snapshot_sha256"] = sha(snapshot)
        validate_episode(row, job, mode, checksum, core.SPECS[pair][0], device)
        core.save(target, row)
        print(pair, mode, key, row["success"], row["steps_env"], row["calls"], flush=True)


class StepEvents:
    def __init__(self, torch, module, steps, stack):
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(steps)]
        stack.callback(module.register_forward_pre_hook(self.before).remove)
        stack.callback(module.register_forward_hook(self.after).remove)
        self.index = 0

    def before(self, *_):
        require(self.index < len(self.events), "Too many action Transformer calls")
        self.events[self.index][0].record()

    def after(self, *_):
        self.events[self.index][1].record()
        self.index += 1

    def values(self):
        require(self.index == len(self.events), "Action Transformer step count differs")
        return [start.elapsed_time(stop) for start, stop in self.events]


def snapshots(core, out, pair, jobs, device):
    base = out / pair
    result = {}
    for job in jobs:
        key = job["id"]
        dense = read(base / "eval" / "dense" / f"{key}.json")
        validate_episode(dense, job, "dense", None, core.SPECS[pair][0], device)
        path = base / "latency_inputs" / f"{key}.npz"
        require(sha(path) == dense["snapshot_sha256"], f"Dense snapshot differs: {pair}/{key}")
        result[key] = dict(snapshot_sha256=dense["snapshot_sha256"], initial_observation=dense["initial_observation"],
                           initial_state=dense["initial_state"], instruction=dense["instruction"])
    keep_json(core, base / "latency_inputs" / "manifest.json", result)
    return result


def replay(core, torch, adapter, out, pair, mode, jobs, device, metric):
    base = out / pair
    plan, checksum = load_map(core, out, pair, mode)
    count = core.SPECS[pair][0]
    inputs = snapshots(core, out, pair, jobs, device)
    header = dict(pair=pair, condition=mode, map_sha256=checksum, reused_cells=len(plan), steps=count,
                  device=device, batch_size=1, warmups=WARMUPS, input_manifest_sha256=json_sha(inputs))
    destination = base / ("latency" if metric == "e2e" else "component") / f"{mode}.json"
    if destination.exists():
        previous = read(destination)
        require(all(previous.get(k) == v for k, v in header.items())
                and [row["episode_id"] for row in previous["samples"]] == [job["id"] for job in jobs],
                f"Timing resume mismatch: {destination}")
        return

    adapter.configure(plan)
    obs = [adapter.load_observation(base / "latency_inputs" / f"{job['id']}.npz") for job in jobs]
    for _ in range(WARMUPS):
        adapter.predict(obs[0], jobs[0])
    torch.cuda.synchronize()

    samples = []
    with ExitStack() as stack:
        events = StepEvents(torch, adapter.action_module, count, stack) if metric == "component" else None
        for job, observation in zip(jobs, obs, strict=True):
            torch.cuda.synchronize()
            if events is None:
                start = time.perf_counter_ns()
                action = adapter.predict(observation, job)
                torch.cuda.synchronize()
                value = dict(policy_ms=(time.perf_counter_ns() - start) / 1_000_000)
            else:
                events.index = 0
                action = adapter.predict(observation, job)
                torch.cuda.synchronize()
                by_step = events.values()
                value = dict(component_ms=sum(by_step), step_ms=by_step)
            key = job["id"]
            samples.append(dict(episode_id=key, **inputs[key], noise_seed=adapter.noise_seed(job),
                                action_sha256=action_sha(action), **value))
    core.save(destination, dict(**header, samples=samples))
    print(pair, mode, metric, len(samples), flush=True)


def tables(out, name, rows):
    target = out / name
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def positive(value):
    return math.isfinite(value) and value > 0


def report(core, out, manifest):
    summary, tasks, steps_rows = [], [], []
    counts = [0, 0, 0]
    for pair, spec in manifest.items():
        base = out / pair
        modes = conditions(spec)
        jobs = spec["eval"]
        keys = [job["id"] for job in jobs]
        steps = core.SPECS[pair][0]
        device = read(base / "eval" / "dense" / f"{keys[0]}.json")["device"]
        inputs = snapshots(core, out, pair, jobs, device)
        for folder, suffix in (("latency", ".json"), ("component", ".json")):
            require({p.stem for p in (base / folder).glob(f"*{suffix}")} == set(modes),
                    f"Wrong {folder} conditions for {pair}")
        require({p.name for p in (base / "eval").iterdir() if p.is_dir()} == set(modes),
                f"Wrong rollout conditions for {pair}")

        for mode in modes:
            plan, checksum = load_map(core, out, pair, mode)
            directory = base / "eval" / mode
            require({path.stem for path in directory.glob("*.json")} == set(keys),
                    f"Wrong rollout keys for {pair}/{mode}")
            e2e = read(base / "latency" / f"{mode}.json")
            component = read(base / "component" / f"{mode}.json")
            for timing in (e2e, component):
                require((timing["pair"], timing["condition"], timing["map_sha256"], timing["steps"], timing["device"])
                        == (pair, mode, checksum, steps, device), f"Timing provenance mismatch for {pair}/{mode}")
                require((timing["batch_size"], timing["warmups"], timing["input_manifest_sha256"], timing["reused_cells"])
                        == (1, WARMUPS, json_sha(inputs), len(plan)), f"Timing settings mismatch for {pair}/{mode}")
                require([s["episode_id"] for s in timing["samples"]] == keys,
                        f"Timing sample order differs for {pair}/{mode}")
            if mode == "dense":
                dense_e2e = e2e["samples"]
                dense_component = component["samples"]

            observations_changed = successes = 0
            for job, a, b, da, db in zip(jobs, e2e["samples"], component["samples"],
                                          dense_e2e, dense_component, strict=True):
                key = job["id"]
                episode = read(directory / f"{key}.json")
                validate_episode(episode, job, mode, checksum, steps, device)
                reference = inputs[key]
                require(all(episode[k] == reference[k] for k in ("initial_state", "instruction")),
                        f"Initial simulator state or instruction differs for {pair}/{mode}/{key}")
                for sample in (a, b):
                    require(all(sample[k] == v for k, v in reference.items())
                            and sample["noise_seed"] == episode["noise_seed"],
                            f"Replay input or noise mismatch: {pair}/{mode}/{key}")
                require(a["action_sha256"] == b["action_sha256"], f"Replay action mismatch: {pair}/{mode}/{key}")
                if episode["initial_observation"] == reference["initial_observation"]:
                    require(a["action_sha256"] == episode["first_action_sha256"],
                            f"Replay differs from first rollout action: {pair}/{mode}/{key}")
                else:
                    observations_changed += 1
                require(positive(a["policy_ms"]) and len(b["step_ms"]) == steps
                        and all(map(positive, b["step_ms"])) and positive(b["component_ms"])
                        and math.isclose(b["component_ms"], sum(b["step_ms"]), abs_tol=1e-6, rel_tol=0),
                        f"Invalid samples for {pair}/{mode}/{key}")
                successes += episode["success"]
                tasks.append(dict(pair=pair, condition=mode, task=job["task"], seed=job["seed"],
                                  success=int(episode["success"]), env_steps=episode["steps_env"], calls=episode["calls"],
                                  e2e_ms=a["policy_ms"], action_ms=b["component_ms"],
                                  e2e_saved_ms=da["policy_ms"]-a["policy_ms"],
                                  action_saved_ms=db["component_ms"]-b["component_ms"]))
            e2e_ms = [v["policy_ms"] for v in e2e["samples"]]
            action_ms = [v["component_ms"] for v in component["samples"]]
            e2e_p50, e2e_p90 = np.percentile(e2e_ms, [50, 90])
            action_p50, action_p90 = np.percentile(action_ms, [50, 90])
            if mode == "dense":
                dense_e2e_p50, dense_action_p50 = e2e_p50, action_p50
            summary.append(dict(pair=pair, condition=mode, n=len(jobs), success=successes,
                                reuse_cells=len(plan), initial_observation_mismatches=observations_changed,
                                e2e_p50_ms=e2e_p50, e2e_p90_ms=e2e_p90,
                                action_p50_ms=action_p50, action_p90_ms=action_p90,
                                e2e_speedup_vs_dense=dense_e2e_p50/e2e_p50,
                                action_speedup_vs_dense=dense_action_p50/action_p50,
                                e2e_reduction_pct=100*(1-e2e_p50/dense_e2e_p50),
                                action_reduction_pct=100*(1-action_p50/dense_action_p50)))
            for step in range(steps):
                p50, p90 = np.percentile([v["step_ms"][step] for v in component["samples"]], [50, 90])
                steps_rows.append(dict(pair=pair, condition=mode, step=step, n=len(jobs), p50_ms=p50, p90_ms=p90))
            counts = [a + len(jobs) for a in counts]
    require(counts == [624, 624, 624] and len(summary) == 26 and len(steps_rows) == 118, "Unexpected final counts")
    tables(out, "summary.csv", summary)
    tables(out, "paired_task_latency.csv", tasks)
    tables(out, "component_by_step.csv", steps_rows)
    print("Verified rollouts=624, E2E=624, action=624")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "rollout", "e2e", "component", "report"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--additional-reference", type=Path)
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("--condition", action="append")
    parser.add_argument("--only", help="Run one rollout key in the selected condition.")
    arg = parser.parse_args()
    project = Path(os.environ["TH_PROJECT"]).resolve()
    out = arg.out.resolve()
    core = import_file("bootstrap_runner", project / "runner.py")
    for pair in PAIRS:
        steps, layers, thresholds = core.SPECS[pair]
        core.SPECS[pair] = (steps, layers, (*thresholds, *ADDITIONAL_THRESHOLDS[pair]))
    if arg.phase == "prepare":
        if arg.reference is None or arg.additional_reference is None:
            parser.error("prepare requires --reference and --additional-reference")
        prepare(core, out, arg.reference.resolve(), arg.additional_reference.resolve())
        return
    manifest = verified_plan(core, out)
    if arg.phase == "report":
        report(core, out, manifest)
        return
    if not arg.pair:
        parser.error("rollout and replay phases require --pair")
    if arg.only and arg.phase != "rollout":
        parser.error("--only applies to smoke rollouts")
    spec = manifest[arg.pair]
    jobs = [job for job in spec["eval"] if arg.only is None or job["id"] == arg.only]
    modes = arg.condition or conditions(spec)
    require(jobs and all(m in conditions(spec) for m in modes), "Unknown condition or episode key")

    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Thor CUDA BF16 is required")
    device = device_info(torch, arg.pair)
    keep_json(core, out / arg.pair / "device.json", device)
    filename = "gr_adapter.py" if arg.pair == PAIRS[0] else "xr_adapter.py"
    module = import_file("thor_pair_adapter", Path(__file__).with_name(filename))
    with torch.inference_mode(), ExitStack() as stack:
        adapter = module.Adapter(project, core, stack)
        for mode in modes:
            if arg.phase == "rollout":
                rollout(core, adapter, out, arg.pair, mode, jobs, device)
            else:
                replay(core, torch, adapter, out, arg.pair, mode, jobs, device, arg.phase)


if __name__ == "__main__":
    main()
```

### GR00T 정책과 simulator 연결

<!-- THOR FILE gr_adapter.py -->
```python
"""GR00T N1.6 PandaOmron closed-loop and fixed-observation policy adapters."""

import hashlib
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import torch


ACTIONS_PER_QUERY = 8
ACTION_WIDTH = 12
LANGUAGE_KEY = "annotation.human.action.task_description"


def checked_actions(actions):
    actions = np.ascontiguousarray(actions, dtype=np.float32)
    if actions.shape != (ACTIONS_PER_QUERY, ACTION_WIDTH) or not np.isfinite(actions).all():
        raise ValueError(f"Unexpected PandaOmron action chunk shape or values: {actions.shape}")
    return actions


def simulator_actions(chunk):
    if len(chunk) != ACTIONS_PER_QUERY:
        raise ValueError("The simulator action chunk has an unexpected step count")
    keys = sorted(chunk[0])
    if any(row.keys() != chunk[0].keys() for row in chunk):
        raise ValueError("The simulator action chunk has inconsistent steps or keys")
    columns = [np.asarray([row[key] for row in chunk], dtype=np.float32).reshape(len(chunk), -1)
               for key in keys]
    return checked_actions(np.concatenate(columns, axis=1))


class InitialCapture:
    """Pass all simulator messages through and inspect the first query only."""

    def __init__(self, connection):
        self.connection = connection
        self.observation = None
        self.actions = None

    def recv(self):
        item = self.connection.recv()
        if self.observation is None and not isinstance(item, dict):
            encoded, step, _, done, _ = item
            if step != 0 or done:
                raise ValueError("The first GR00T simulator reply must be the reset observation")
            self.observation = {
                key: value if isinstance(value, str) else
                np.frombuffer(value[2], dtype=value[0]).reshape(value[1]).copy()
                for key, value in encoded.items()
            }
        return item

    def send(self, item):
        if self.actions is None and "chunk" in item:
            self.actions = simulator_actions(item["chunk"])
        self.connection.send(item)


class Adapter:
    steps = 4

    def __init__(self, project, core, stack):
        self.project = Path(project).resolve()
        self.core = core
        self.stack = stack
        self.connection = None
        kitchen = self.project / "groot16-robocasa"
        sys.path.insert(0, str(self.project / "groot/n16"))
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from reuse import ReuseController

        self.kitchen = kitchen
        self.rc = core.load_module("thor_groot_kitchen_runner", kitchen / "run.py")
        if list(self.rc.TASKS.items()) != list(core.KITCHEN.items()):
            raise ValueError("GR00T ordered Kitchen task manifest differs from the plan")
        self.task_index = {task: index for index, task in enumerate(self.rc.TASKS)}
        self.policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON, str(self.rc.MODELDIR), device="cuda:0")
        self.controller = ReuseController(self.policy.model.action_head)
        if self.controller.head.num_inference_timesteps != self.steps or len(self.controller.blocks) != 32:
            raise ValueError("Expected the native 4-step, 32-layer GR00T action head")
        self.action_module = self.controller.dit

    def configure(self, plan):
        self.plan = tuple(tuple(cell) for cell in plan)
        self.controller.configure(self.steps, self.plan)

    def noise_seed(self, job):
        return 100000 * job["seed"] + 1000 * self.task_index[job["task"]]

    @staticmethod
    def observation_sha256(observation):
        digest = hashlib.sha256()
        keys = sorted(key for key in observation if key.startswith("video."))
        if not keys:
            raise ValueError("GR00T observation has no camera frames")
        for key in keys:
            digest.update(observation[key].tobytes())
        return digest.hexdigest()

    @staticmethod
    def load_observation(path):
        with np.load(path, allow_pickle=False) as archive:
            observation = {key: archive[key] for key in archive.files}
        language = observation[LANGUAGE_KEY]
        if language.ndim != 0 or language.dtype.kind != "U":
            raise ValueError("GR00T capture instruction is not a scalar Unicode string")
        observation[LANGUAGE_KEY] = language.item()
        return observation

    def simulator(self):
        if self.connection is None:
            xiaomi = self.project / "xiaomi"
            env = dict(os.environ)
            interpreter = Path(env["TH_ROBO_PY"])
            sim_lib = interpreter.parent.parent / "lib"
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (
                str(sim_lib), env.get("TH_ROBO_LD_LIBRARY_PATH"),
            )))
            env["PYTHONPATH"] = os.pathsep.join(map(str, (
                self.kitchen / "cache/sim-overlay",
                xiaomi / "sim-overlay",
                self.kitchen / "upstream/external_dependencies/robocasa",
                xiaomi / "robosuite-src",
            )))
            self.connection = self.core.pipe_worker(
                self.stack, [str(interpreter), str(self.kitchen / "sim_worker.py"), "--fd"], env,
            )
        return self.connection

    def rollout(self, job, condition, observation_path=None):
        captured = InitialCapture(self.simulator())
        config = {"steps": self.steps, "plan": self.plan}
        result = self.rc.run_episode(
            captured, self.policy, self.controller, condition, config, job["task"], job["seed"], Lock(),
        )
        if captured.observation is None or captured.actions is None or result["calls"] < 1:
            raise ValueError(f"No valid GR00T policy query in {job['id']}")
        if self.observation_sha256(captured.observation) != result["initial_rgb_sha256"]:
            raise ValueError(f"GR00T captured RGB differs from the pinned runner for {job['id']}")
        if observation_path is not None:
            path = Path(observation_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, **captured.observation)
            temporary.replace(path)
        return {
            "success": bool(result["success"]),
            "steps_env": int(result["env_steps"]),
            "calls": int(result["calls"]),
            "initial_state": result["initial_state_sha256"],
            "initial_observation": result["initial_rgb_sha256"],
            "instruction": result["instruction"],
            "first_action_sha256": hashlib.sha256(captured.actions.tobytes()).hexdigest(),
        }

    @torch.inference_mode()
    def predict(self, observation, job):
        self.controller.begin(self.noise_seed(job))
        prediction, _ = self.policy.get_action(self.rc.nested(observation, self.policy))
        if self.controller.reused != len(self.plan):
            raise ValueError("Observed GR00T branch reuse count differs from the fixed map")
        columns = []
        for key in sorted(prediction):
            values = np.asarray(prediction[key])
            if values.ndim != 3 or values.shape[0] != 1 or values.shape[1] < ACTIONS_PER_QUERY:
                raise ValueError(f"Invalid GR00T action tensor for {key}: {values.shape}")
            columns.append(values[0, :ACTIONS_PER_QUERY])
        return checked_actions(np.concatenate(columns, axis=1))
```

### Xiaomi 정책과 simulator 연결

<!-- THOR FILE xr_adapter.py -->
```python
"""XR-1 RoboCasa adapter for closed-loop rollouts and in-process Thor replay."""
import ast
from contextlib import nullcontext
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor


STEPS = 5
ACTIONS = 10


def action_digest(actions):
    return hashlib.sha256(np.ascontiguousarray(actions[:ACTIONS]).tobytes()).hexdigest()


def encode_request(data):
    # Preserve the pinned LocalClient's tensor representation. The direct replay
    # path skips only IPC, not processor inputs, dtype conversion or decoding.
    arrays = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            value = (value.float() if value.dtype == torch.bfloat16 else value).numpy()
        arrays[key] = value
    return arrays


def load_eval_client(path):
    """Import the pinned EvalClient without importing simulator-only modules."""
    tree = ast.parse(path.read_text(), filename=str(path))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("STATE_DIM", "ROBOT_TYPE", "ACTION_DIM"):
                constants[name] = ast.literal_eval(node.value)
    if constants != {"STATE_DIM": 60, "ROBOT_TYPE": "robocasa_mg", "ACTION_DIM": 7}:
        raise ValueError("Xiaomi RoboCasa evaluator constants differ from the pinned contract")
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EvalClient"]
    if len(classes) != 1:
        raise ValueError("Expected the pinned Xiaomi EvalClient")
    scope = {"__name__": "_thor_xiaomi_replay", "np": np, **constants}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), scope)
    return scope["EvalClient"]


class Adapter:
    def __init__(self, project, core, stack):
        self.xiaomi = Path(project) / "xiaomi"
        self.core, self.stack = core, stack
        sys.path.insert(0, str(self.xiaomi))
        from action_reuse import ActionReuse
        from run_server import load_model, to_device

        torch.set_float32_matmul_precision("highest")
        self.model = load_model()
        self.engine = ActionReuse(self.model)
        self.action_module = self.model.dit
        if len(self.action_module.layers) != 36 or len(self.engine.branches) != 72:
            raise ValueError("Xiaomi action Transformer differs from the 36-layer contract")
        self.to_device = to_device
        self.cells = set()
        self.conn = None
        eval_client = load_eval_client(self.xiaomi / "upstream/eval_robocasa/main.py")
        self.policy = eval_client.__new__(eval_client)
        self.policy.processor = AutoProcessor.from_pretrained(
            str(self.xiaomi / "ckpt"), trust_remote_code=True, use_fast=False
        )
        self.policy.client = self.decode_direct

    def configure(self, plan):
        self.cells = {(step, 2 * layer + int(branch == "mlp")) for step, layer, branch in plan}

    @staticmethod
    def noise_seed(job):
        # The official evaluator hardcodes this request seed for every query.
        return 42

    @staticmethod
    def load_observation(path):
        with np.load(path, allow_pickle=False) as saved:
            proprio = saved["proprio"]
            images = saved["images"]
            instruction = str(saved["instruction"].item())
        if proprio.shape != (8,) or images.shape != (3, 256, 256, 3) or images.dtype != np.uint8:
            raise ValueError("Invalid Xiaomi RoboCasa replay observation")
        return proprio, [Image.fromarray(image) for image in images], instruction

    def infer(self, arrays):
        if arrays["seed"] != self.noise_seed(None):
            raise ValueError("Xiaomi request seed changed")
        inputs = self.to_device(arrays, self.model)
        reuse = self.engine.activate("reuse", self.cells) if self.cells else nullcontext()
        with reuse:
            result = self.model(**inputs, num_steps=STEPS).actions
            if self.cells and self.engine.step != STEPS - 1:
                raise ValueError("Xiaomi denoising schedule changed")
        return result.float().cpu()

    def decode_direct(self, **data):
        actions = self.infer(encode_request(data))
        return self.policy.processor.decode_action(actions, robot_type=data["task_id"])

    @torch.inference_mode()
    def predict(self, observation, job):
        proprio, images, instruction = observation
        return self.policy(proprio, images, instruction)[:ACTIONS]

    @torch.inference_mode()
    def rollout(self, job, condition, observation_path=None):
        if self.conn is None:
            env = dict(os.environ)
            sim_python = Path(env["TH_ROBO_PY"])
            env["PYTHONPATH"] = ":".join(str(self.xiaomi / path) for path in (
                "sim-overlay", "sim-source", "robosuite-src"
            ))
            sim_libs = env.get("TH_ROBO_LD_LIBRARY_PATH", env.get("LD_LIBRARY_PATH", ""))
            env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(sim_python.parent.parent / "lib"), sim_libs)))
            self.conn = self.core.pipe_worker(
                self.stack,
                [str(sim_python), str(Path(__file__).resolve()), "worker", str(self.xiaomi)],
                env,
            )
        outfile = None if observation_path is None else str(Path(observation_path).resolve())
        self.conn.send((job, outfile))
        while True:
            mode, data = self.core.recv(self.conn)
            if mode == "episode":
                return data
            if mode != "native5":
                raise ValueError(f"Unexpected Xiaomi simulation message: {mode}")
            output = self.infer(data).numpy()
            self.conn.send(((output.shape, output.tobytes()), 0.0))


def worker(folder, fd):
    sys.path.insert(0, str(folder))
    import run_sim as sim

    processor = AutoProcessor.from_pretrained(
        str(folder / "ckpt"), trust_remote_code=True, use_fast=False
    )
    with Connection(fd) as conn:
        for request in iter(conn.recv, None):
            job, outfile = request
            if sim.xr.TASK_MAX_STEPS[job["task"]] != job["cap"]:
                raise ValueError("Xiaomi task horizon differs from the benchmark plan")
            captured = {}
            first_hash = None

            class CapturePolicy(sim.xr.EvalClient):
                def __call__(self, state, images, instruction, *args, **kwargs):
                    nonlocal first_hash
                    if first_hash is None and outfile is not None:
                        captured.update(
                            proprio=np.array(state, copy=True),
                            images=np.stack([np.asarray(image) for image in images]),
                            instruction=np.asarray(instruction),
                        )
                    actions = super().__call__(state, images, instruction, *args, **kwargs)
                    if actions.shape != (10, 7) or not np.isfinite(actions).all():
                        raise ValueError("Invalid Xiaomi action chunk")
                    if first_hash is None:
                        first_hash = action_digest(actions)
                    return actions

            try:
                policy = CapturePolicy.__new__(CapturePolicy)
                policy.processor = processor
                policy.client = sim.LocalClient(processor, conn)
                policy.client.variant = "native5"
                row = sim.episode(job["task"], job["seed"], "native5", policy, folder)
                if first_hash is None:
                    raise ValueError("Xiaomi episode returned no policy query")
                if outfile is not None:
                    path = Path(outfile)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(".npz.partial")
                    with temporary.open("wb") as output:
                        np.savez_compressed(
                            output, **captured, initial_observation_sha256=np.asarray(row["initial_rgb_state_sha256"])
                        )
                    temporary.replace(path)
                conn.send(("episode", {
                    "success": bool(row["success"]),
                    "steps_env": row["steps"],
                    "calls": row["calls"],
                    "initial_state": row["initial_state_sha256"],
                    "initial_observation": row["initial_rgb_state_sha256"],
                    "instruction": row["instruction"],
                    "first_action_sha256": first_hash,
                }))
            except Exception:
                conn.send({"error": traceback.format_exc()})
                raise


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "worker":
        raise SystemExit("usage: xr_adapter.py worker XIAOMI_PROJECT FD")
    worker(Path(sys.argv[2]), int(sys.argv[3]))
```

### CoCo Style 그림

<!-- THOR FILE plot_thor_robocasa.py -->
```python
"""Render the two Thor timing passes using the published CoCo layout."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

CHARTS = (
    ("e2e_latency", "End-to-end policy\nlatency (ms)", (("P50", "e2e_p50_ms"), ("P90", "e2e_p90_ms")), "numeric"),
    ("action_latency", "Action Transformer\nlatency (ms)", (("P50", "action_p50_ms"), ("P90", "action_p90_ms")), "numeric"),
    ("e2e_speedup", "End-to-end speedup\nvs. dense (×)", (("P50 speedup", "e2e_speedup_vs_dense"),), "speedup"),
    ("action_speedup", "Action Transformer\nspeedup vs. dense (×)", (("P50 speedup", "action_speedup_vs_dense"),), "speedup"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--style", required=True, type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("robocasa_coco_style", args.style)
    style = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style)
    family = style.configure_fonts_and_style()
    summary_path = args.out / "summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as file:
        raw = list(csv.DictReader(file))
    plan = json.loads((args.out / "plan.json").read_text())
    summaries = {}
    for pair, _, _, _, _ in style.PANELS:
        rows = [row for row in raw if row["pair"] == pair]
        expected = ["dense", *(f"th{v}" for v in plan[pair]["thresholds"])]
        if [row["condition"] for row in rows] != expected or any(int(row["n"]) != 24 for row in rows):
            raise ValueError(f"Expected 24 fixed observations in each condition of {pair}")
        summaries[pair] = []
        for row in rows:
            values = {key: float(row[key]) for _, _, series, _ in CHARTS for _, key in series}
            if not all(math.isfinite(value) and value > 0 for value in values.values()):
                raise ValueError(f"Invalid timing statistics for {pair}/{row['condition']}")
            summaries[pair].append(dict(condition=row["condition"], **values))

    destination = args.out / "figures"
    destination.mkdir(exist_ok=True)
    dataset = {"caption": "Fixed-input replay (24 observations per model and condition, seed 0)",
               "observations_per_model_and_condition": 24, "seed": 0}
    provenance = {"summary.csv": hashlib.sha256(summary_path.read_bytes()).hexdigest()}
    reports = [style.draw_figure(destination, (*chart, "thor-fixed-input"), summaries, provenance,
                                 family, {"thor-fixed-input": dataset}) for chart in CHARTS]
    (destination / "figure_generation_report.json").write_text(json.dumps({
        "style_spec": "CoCo Style Figure v1.6", "benchmark": "RoboCasa Kitchen 24 on Jetson Thor",
        "dataset": dataset, "figures": reports,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
```
