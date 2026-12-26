# Jetson Thor · LIBERO cosine-threshold 지연시간 평가 계획

## 1. 실행 범위와 횟수

RTX 5090에서 검증한 **π0.5 · LIBERO**와 **GR00T N1.6 · LIBERO**의 고정 재사용 맵을 Jetson Thor에서 다시 평가한다. 모델별 체크포인트, 전후처리, denoising 스케줄, 13개 태스크를 유지한다. Thor 자체의 dense 지연시간을 각 맵의 기준으로 사용한다.

| 모델 · 벤치마크 | 기본 denoising · action Transformer | 태스크 | 모델당 조건 | 정식 롤아웃 |
|---|---|---:|---:|---:|
| π0.5 · LIBERO | 10스텝 · Gemma action expert 18층 | 13 | 12 | 156 |
| GR00T N1.6 · LIBERO | 4스텝 · action DiT 32층 | 13 | 12 | 156 |
| **합계** | | | | **312** |

- 조건은 `dense`와 **0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.78**이다. 태스크당·모델당·조건당 한 에피소드만 실행한다. Dense 26회와 맵 적용 286회다.
- 각 모델에서 dense 13회의 첫 raw 관측을 저장한다. 모델별 조건마다 같은 13개 관측을 재생해 **E2E 312호출**과 **action 구간 312호출**을 별도 패스로 측정한다. 관측 재생은 시뮬레이터를 새로 시작하지 않는다. 각 패스의 제외 워밍업은 조건·모델당 3호출로 총 72호출이다. 실행 전 스모크 테스트와 장애 진단 기록은 별도 폴더에 둔다.
- 보정 데이터와 맵은 5090 공개본을 사용한다. Thor에서 새 코사인 프로파일 수집 또는 맵 피팅을 진행하는 경우에는 별도 실험 ID를 부여한다.
- 이 문서의 GPU 실행 명령과 Thor의 실제 의존성 조합은 장비에서 사전 검증할 항목이다. 이 문서는 Thor 실측 결과를 포함하지 않는다.

## 2. 저장소에서 찾아볼 자료

기준 소스는 `f1ddc401a98c5bc8b90855e26cd4b1218d836bce`다. 아래 5090 패키지들의 `artifact_manifest.json`과 `artifact_checksums.sha256`에 실험 산출물의 크기와 해시가 있다. 체크포인트는 4절의 리비전으로 별도로 받는다.

| 위치 | 내용과 Thor에서의 사용 |
|---|---|
| [`Threshold_based/5090`](../5090/) | Dense와 Th 0.98·0.96·0.94의 두 모델 결과. `plan.json`은 원래 작업 목록, `<pair>/profile.tar.gz`는 코사인 보정 자료, `<pair>/eval.tar.gz`는 에피소드 원기록, `<pair>/latency/`는 독립 E2E 시간을 담는다. 압축 해제 및 해시 검증 절차는 [`ARCHIVES.md`](../5090/ARCHIVES.md)에 있다. |
| [`additional_th092_th090`](../5090/additional_th092_th090/) | 0.92·0.90 맵, 새 에피소드·지연시간, 전체 여섯 조건 비교. |
| [`additional_th088_th086`](../5090/additional_th088_th086/) | 0.88·0.86 맵과 원자료, 전체 여덟 조건 비교. |
| [`additional_th084_th078`](../5090/additional_th084_th078/) | 0.84·0.82·0.80·0.78 맵과 원자료. `summary.csv`, `by_task.csv`, `paired_latency.csv` 및 `figures/`에 전체 12조건 비교가 있다. `provenance/`에는 직렬·병렬 확인, 맵·입력 감사와 초기 관측 재검증 기록이 있다. |
| [`additional_th084_th078/component`](../5090/additional_th084_th078/component/) | GR00T action DiT와 π0.5 Gemma action expert의 독립 CUDA 이벤트 원자료 및 전체 12조건 집계. `gr00t-action-dit.csv`, `by_step.csv`, `report.ko.md`가 있다. |
| [`Threshold_based/H100/bootstrap`](../H100/bootstrap/) | H100에서 GR00T·Xiaomi RoboCasa 실행 환경을 준비하는 코드 묶음과 설치 안내. RoboCasa 태스크, 실행기와 체크포인트 경로는 이번 LIBERO 행렬에 사용하지 않는다. |
| [`Threshold_based/H100/success_rate`](../H100/success_rate/) | H100의 GR00T N1.6·Xiaomi-Robotics-1 RoboCasa Kitchen 24 성공률 결과. 모델·조건당 240회, 합계 2,400회의 롤아웃과 맵·코사인 보정 원자료를 담는다. |
| [`3FLOOR.tar.gz`](../../3FLOOR.tar.gz) | 원본 π0.5 연구 아카이브. 내부 `3FLOOR/thor/setup_thor.sh`, `pi05_reuse_map.py`, `sample_obs.pt`가 환경·wrapper·토크나이저 검증에 쓰인다. 원본 `run_all.sh`와 `measure_latency.py`는 미리 전처리한 관측 3개로 측정하며 별도 step 감소·컴파일·옵션 sweep을 포함한다. |
| [`H100_transfer/groot/n16/protocol.json`](../../H100_transfer/groot/n16/protocol.json) | GR00T LIBERO 체크포인트, 정책 소스, 노이즈 계약과 시뮬레이터 버전 근거. 상위 전송 폴더에는 별도의 이전 M40 실험도 있다. |

`<pair>`는 `pi-libero` 또는 `gr00t-libero`다. 공개 latency JSON은 관측 해시·seed·시간·액션 해시를 담고 있다. 픽셀 배열이 든 `latency_inputs/*.npz`는 GitHub에 포함되지 않았으므로 Thor dense 롤아웃에서 생성한다.

### 2.1 사용할 코드

| 실행 역할 | 읽을 파일 |
|---|---|
| 에피소드 계획, 시뮬레이터 연결, 맵 검증·적용, 폐루프와 집계 | [최신 `runner.py`](../5090/additional_th084_th078/reproduction/th-cosine-5090-084-078/runner.py) |
| 동일 관측에서 정책 E2E 측정 | [`time_5090.py`](../5090/additional_th084_th078/reproduction/th-cosine-5090-084-078/time_5090.py) |
| action Transformer 스텝별 CUDA 이벤트 계측 | [`component/measure_component.py`](../5090/additional_th084_th078/reproduction/th-cosine-5090-084-078/component/measure_component.py) |
| π0.5 정책·프로세서·strict load | [`cosine-pilot/pi05-libero/run.py`](../5090/reproduction/cosine-pilot/pi05-libero/run.py), 원본 아카이브의 `thor/pi05_reuse_map.py` |
| LIBERO reset과 stepping, GR00T IO 및 재사용 | [`simulation.py`](../5090/reproduction/groot/n16/simulation.py), [`sim_env.py`](../5090/reproduction/groot/n16/sim_env.py), [`execution.py`](../5090/reproduction/groot/n16/execution.py), [`reuse.py`](../5090/reproduction/groot/n16/reuse.py), [`paired-noise.patch`](../5090/reproduction/groot/n16/paired-noise.patch) |
| 프로토콜 차이·분석 참고 | [`protocol_changes.json`](../5090/reproduction/protocol_changes.json), [기존 상세 런북](../5090/reproduction/th-cosine-native-results/runbook.ko.md), [코코 스타일 코드](../5090/reproduction/coco_style.py) |

5090의 `environment.sh`·`run-pair-5090.sh`·`orchestrate_5090.py`에는 해당 호스트의 경로, 조건 묶음, 메모리·병렬 실행 정책이 있다. Thor에서는 `4~7`의 단독 실행 절차를 사용한다.

## 3. 맵과 태스크 고정

`B=Threshold_based/5090`로 두면 맵 경로는 아래와 같다. 컨디션 이름은 예를 들어 `th0.80`이고, 파일명도 `th0.80.json`이다. `dense`는 코드에서 빈 계획을 쓰고 초기 denoising 스케줄을 유지한다.

| 임계값 | 각 모델의 맵 위치 |
|---|---|
| 0.98, 0.96, 0.94 | `B/<pair>/maps/th0.XX.json` |
| 0.92, 0.90 | `B/additional_th092_th090/<pair>/maps/th0.XX.json` |
| 0.88, 0.86 | `B/additional_th088_th086/<pair>/maps/th0.XX.json` |
| 0.84, 0.82, 0.80, 0.78 | `B/additional_th084_th078/<pair>/maps/th0.XX.json` |

| Th 순서 | .98 | .96 | .94 | .92 | .90 | .88 | .86 | .84 | .82 | .80 | .78 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| π0.5 재사용 칸 / 360 | 157 | 212 | 231 | 247 | 256 | 264 | 265 | 277 | 278 | 283 | 288 |
| GR00T 재사용 칸 / 256 | 47 | 81 | 105 | 119 | 130 | 138 | 145 | 147 | 158 | 164 | 169 |

각 맵의 `plan`은 `[step, layer, "attn" 또는 "mlp"]` 행 목록이다. 보정 때 에피소드마다 같은 총 가중치를 주고 분기 출력 간 코사인의 경험적 P10을 구했다. 마지막 실제 계산 스텝의 출력과 현재 스텝 간 P10이 Th 이상이면 해당 칸을 재사용한다. Thor 런타임은 이미 고정된 계획을 읽고 정책 호출마다 캐시를 초기화한다. step 0은 항상 계산한다. 재사용 비율의 분모는 모든 스텝·층의 attention·MLP 칸이며 실측 지연시간과 따로 보고한다.

| LIBERO suite | 태스크 | 초기 상태 index | 환경 최대 스텝 | 에피소드 seed |
|---|---|---:|---:|---|
| `libero_spatial` | 0–9 | 0 | 280 | `1000 + 100*task` |
| `libero_10` | 0, 8, 9 | 0 | 520 | `5000 + 100*task` |

- 기존 평가 집합(태스크당 init 0–9)에서 **미리 지정한 init 0 한 개**를 취한다. 기존 프로파일링의 init 20·21과 겹치지 않는다. 첫 작업 ID는 `libero_spatial_t00_i00`이고 마지막은 `libero_10_t09_i00`이다. 같은 13개를 양 모델과 모든 조건에 사용한다.
- 정책의 호출 인덱스를 0부터 세고 `noise_seed = episode_seed*1000 + call_index`를 유지한다. π0.5는 CPU FP32 `(1,50,32)`, GR00T는 CPU FP32 `(1,50,128)` 노이즈를 받아 자기 정책의 dtype·device로 보낸다.
- 모델 호출당 환경 액션은 최대 10개, 관측 카메라는 256×256 두 개, reset 뒤 안정화는 10회, 제어는 relative로 유지한다. 종료·성공은 시뮬레이터의 공식 플래그와 환경 horizon을 따른다.

## 4. Thor 환경과 가중치

### 4.1 디스크, 장비, 실행기

Thor에 `/data1` NVMe가 실제로 마운트돼 있으면 그 아래를 사용한다. 다른 경로를 쓰는 Thor는 해당 대용량 마운트의 절대경로를 지정한다. 체크포인트, HF 캐시, simulator 자산과 결과를 이 경로에 둔다. 결과는 실행마다 별도 `TH_OUT`에 쓴다.

```bash
set -euo pipefail
export TH_DISK=/data1
export TH_REPO="$TH_DISK/3FLOOR-thor-src"
export TH_PROJECT="$TH_DISK/3floor-thor"
export TH_OUT="$TH_PROJECT/runs/thor-libero-init0-$(date +%Y%m%d-%H%M%S)"
export HF_HOME="$TH_PROJECT/cache/hf"
export TH_PI_TOKENIZER="$TH_PROJECT/cache/tokenizer/paligemma.model"
export LIBERO_CONFIG_PATH="$TH_PROJECT/cache/libero-config"

findmnt --target "$TH_DISK"
df -h "$TH_DISK"
mkdir -p "$TH_OUT/logs" "$HF_HOME" "$LIBERO_CONFIG_PATH" "$(dirname "$TH_PI_TOKENIZER")"
git clone https://github.com/MyeongHyeonCho/3FLOOR.git "$TH_REPO"
git -C "$TH_REPO" checkout --detach f1ddc401a98c5bc8b90855e26cd4b1218d836bce
{
  date -Is
  uname -m
  uname -r
  cat /etc/os-release
  cat /etc/nv_tegra_release
  dpkg-query -W nvidia-l4t-core nvidia-jetpack 2>/dev/null || true
  command -v nvidia-smi >/dev/null && nvidia-smi -L || true
} > "$TH_OUT/logs/platform.txt"
```

`$TH_REPO`는 이 런북에서 사용하는 입력 자료의 고정 체크아웃이다. 런북은 GitHub `main`에서 열어 둔다. 실제 JetPack/L4T와 해당 릴리스의 aarch64 CUDA/PyTorch를 사용한다. Torch의 CUDA availability, GPU capability, BF16, CUDA 이벤트, EGL을 실제 실행으로 확인한다. Thor 환경에는 ARM용 wheel 또는 해당 릴리스의 컨테이너를 쓴다. [NVIDIA Jetson Thor CUDA 설정](https://docs.nvidia.com/jetson/agx-thor-devkit/user-guide/latest/setup_cuda.html) · [NVIDIA Jetson PyTorch 호환표](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)

### 4.2 π0.5 정책 환경

원본 아카이브의 SHA-256은 `8b992ba842cfc0757d983a01cc03719d199f3b0710f2e33418abdeb6a78beff5`다. 아카이브와 pinned 소스를 준비한다. Thor에서 CUDA Torch와 호환 torchvision이 실제로 import되는 정책 Python을 먼저 선택한다. 시스템에 설치된 CUDA Torch를 계승하는 방식이라면 아래처럼 venv를 만든다.

```bash
mkdir -p "$TH_PROJECT/source" "$TH_PROJECT/cosine-pilot/pi05-libero/runtime"
printf '%s  %s\n' \
  8b992ba842cfc0757d983a01cc03719d199f3b0710f2e33418abdeb6a78beff5 \
  "$TH_REPO/3FLOOR.tar.gz" | sha256sum -c -
tar -xzf "$TH_REPO/3FLOOR.tar.gz" -C "$TH_PROJECT/source"

PI_SRC="$TH_PROJECT/source/3FLOOR/third_party/lerobot"
mkdir -p "$(dirname "$PI_SRC")"
git clone https://github.com/huggingface/lerobot.git "$PI_SRC"
git -C "$PI_SRC" checkout --detach cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29

python3 -m venv --system-site-packages "$TH_PROJECT/env-pi"
export TH_PI_PY="$TH_PROJECT/env-pi/bin/python"
"$TH_PI_PY" -c 'import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__)'
"$TH_PI_PY" - <<'PY' > "$TH_OUT/logs/pi-torch-constraints.txt"
from importlib.metadata import version
for name in ("torch", "torchvision"):
    print(f"{name}=={version(name)}")
PY
"$TH_PI_PY" -m pip install -c "$TH_OUT/logs/pi-torch-constraints.txt" -e "$PI_SRC"
"$TH_PI_PY" -m pip install -c "$TH_OUT/logs/pi-torch-constraints.txt" \
  "transformers @ git+https://github.com/huggingface/transformers.git@dcddb970176382c0fcf4521b0c0e6fc15894dfe0" \
  sentencepiece safetensors huggingface_hub
```

`3FLOOR/thor/setup_thor.sh`에는 같은 LeRobot·transformers 커밋이 들어 있다. 스크립트의 기본 체크포인트 다운로드는 리비전을 고정하지 않으므로 이번 측정은 `4.4`의 다운로드와 해시 검증을 사용한다. 일반 transformers의 Gemma 구현은 이 러너가 쓰는 adaRMS와 gated residual 경로를 제공하지 않는다. π 전용 fork를 GR00T 환경에 설치하지 않는다. [LeRobot 고정 커밋](https://github.com/huggingface/lerobot/tree/cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29) · [transformers 고정 커밋](https://github.com/huggingface/transformers/tree/dcddb970176382c0fcf4521b0c0e6fc15894dfe0)

### 4.3 GR00T 정책과 LIBERO simulator 환경

GR00T는 NVIDIA 소스 `ead52833afbbf4243f8cd5e7664f48a94de03b19`의 N1.6 실행 경로에 공개 `paired-noise.patch`를 한 번 적용한다. `TH_GR_PY`와 `SIM_PYTHON`을 서로 다른 Thor Python 환경으로 준비한다. GR00T의 5090 기록은 Torch 2.9.0+cu128, transformers 4.51.3, FlashAttention 2.8.3이다. 같은 정책 커밋의 **Thor용** lock은 Python 3.12, CUDA 13 계열, Torch 2.10.0, torchvision 0.25.0, transformers 4.51.3, FlashAttention 2.8.4로 구성돼 있다. Thor에서는 실제 호스트/컨테이너와 맞는 lock을 사용하고 실측한 버전을 기록한다. [GR00T Thor 설치 스크립트](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/scripts/deployment/thor/install_deps.sh) · [Thor용 의존성 정의](https://github.com/NVIDIA/Isaac-GR00T/blob/ead52833afbbf4243f8cd5e7664f48a94de03b19/scripts/deployment/thor/pyproject.toml)

```bash
BASE="$TH_REPO/Threshold_based/5090"
G="$TH_PROJECT/groot/n16"
mkdir -p "$G"
git clone https://github.com/NVIDIA/Isaac-GR00T.git "$G/upstream"
git -C "$G/upstream" checkout --detach ead52833afbbf4243f8cd5e7664f48a94de03b19
git -C "$G/upstream" apply --check "$BASE/reproduction/groot/n16/paired-noise.patch"
git -C "$G/upstream" apply "$BASE/reproduction/groot/n16/paired-noise.patch"
# Thor 파이썬·CUDA 스택을 사전 확인한 뒤 Thor 호스트나 전용 컨테이너에서 설치한다.
(cd "$G/upstream" && bash scripts/deployment/thor/install_deps.sh)
export TH_GR_PY="$G/upstream/.venv/bin/python"
```

NVIDIA 설치 스크립트는 host 패키지를 설치하고 CUDA 13 경로를 사용한다. 작업할 Thor의 릴리스와 해당 스크립트의 전제부터 확인한다. 문서화된 컨테이너를 사용한다면 양 정책 환경과 simulator가 같은 Thor에서 동일한 GPU 및 EGL에 접근하도록 구성한다. GR00T Eagle backbone은 FlashAttention 2 및 BF16 경로가 있어야 한다. import에 더해 `5.3`의 실제 BF16 커널과 정책 forward 스모크를 통과시킨다.

LIBERO 자산은 5090에서 사용한 `Lifelong-Robot-Learning/LIBERO@8f1084e3132a39270c3a13ebe37270a43ece2a01`를 준비한다. simulator 환경의 참조 버전은 `hf-libero==0.1.3`, `robosuite==1.4.0`, `mujoco==3.3.1`, `gymnasium==0.29.1`, `PyOpenGL==3.1.10`, `hf-egl-probe==1.0.1`이다. simulator에서 init state를 읽을 수 있도록 ARM Torch도 제공한다.

```bash
LIBERO_SRC="$TH_PROJECT/source/LIBERO"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_SRC"
git -C "$LIBERO_SRC" checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python3 -m venv --system-site-packages "$TH_PROJECT/env-sim"
export SIM_PYTHON="$TH_PROJECT/env-sim/bin/python"
"$SIM_PYTHON" -m pip install hf-libero==0.1.3 robosuite==1.4.0 mujoco==3.3.1 \
  gymnasium==0.29.1 PyOpenGL==3.1.10 hf-egl-probe==1.0.1
"$SIM_PYTHON" -c 'import torch, libero, robosuite, mujoco, gymnasium; print(mujoco.__version__, gymnasium.__version__)'

LIBERO_BENCH="$LIBERO_SRC/libero/libero"
for path in assets bddl_files init_files; do test -d "$LIBERO_BENCH/$path"; done
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: "$LIBERO_BENCH"
bddl_files: "$LIBERO_BENCH/bddl_files"
init_states: "$LIBERO_BENCH/init_files"
assets: "$LIBERO_BENCH/assets"
datasets: "$LIBERO_SRC/libero/datasets"
EOF
```

`LIBERO_CONFIG_PATH`에는 `config.yaml`이 든 **디렉터리**를 지정한다. 실제 MuJoCo 렌더링으로 두 카메라, reset, 액션 전달과 성공 플래그를 확인한다. 참조 ARM 의존성이 호스트에서 풀리지 않으면 ARM wheel 또는 소스 빌드를 먼저 준비하고 사용한 버전 차이를 기록한다. [LIBERO 고정 자산 커밋](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)

### 4.4 고정 체크포인트와 토크나이저

| 모델 | Hugging Face 저장소와 리비전 | 정확한 실행 경로 |
|---|---|---|
| π0.5 | [`lerobot/pi05_libero_finetuned@7152f13e34c6c115d808aea0e5d08aca74eac14b`](https://huggingface.co/lerobot/pi05_libero_finetuned/tree/7152f13e34c6c115d808aea0e5d08aca74eac14b) | `$TH_PROJECT/cosine-pilot/pi05-libero/runtime/checkpoint` |
| GR00T | [`0xAnkitSingh/GR00T-N1.6-LIBERO@d690a226ad06e81736786f56cf879d2ed1dd3f0f`](https://huggingface.co/0xAnkitSingh/GR00T-N1.6-LIBERO/tree/d690a226ad06e81736786f56cf879d2ed1dd3f0f) | `$TH_PROJECT/groot/n16/checkpoints/libero` |

온라인 준비 단계에서 `google/paligemma-3b-pt-224`의 접근 권한을 받은 HF 계정을 사용한다. 승인을 받은 계정의 Hinton HF 캐시나 `paligemma_tokenizer.model`을 이전할 수도 있다. π0.5 런타임은 원본 `sample_obs.pt`의 세 예시에서 토큰 ID와 attention mask가 동일한지 검사한다. 체크포인트의 config, processor, stats, index 등 추론에 필요한 파일을 같이 둔다. 폴더에 가중치만 복사하면 로더가 실패할 수 있다. [PaliGemma tokenizer 저장소](https://huggingface.co/google/paligemma-3b-pt-224)

```bash
# 캐시가 비어 있을 때 온라인 셸에서 실행한다. HF 승인이 필요하면 먼저 hf auth login.
HF_HUB_OFFLINE=0 "$TH_PI_PY" - <<'PY'
import os
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download, snapshot_download
root = Path(os.environ["TH_PROJECT"])
snapshots = (
    ("lerobot/pi05_libero_finetuned", "7152f13e34c6c115d808aea0e5d08aca74eac14b",
     "cosine-pilot/pi05-libero/runtime/checkpoint"),
    ("0xAnkitSingh/GR00T-N1.6-LIBERO", "d690a226ad06e81736786f56cf879d2ed1dd3f0f",
     "groot/n16/checkpoints/libero"),
)
for repo, ref, dest in snapshots:
    snapshot_download(repo_id=repo, revision=ref, local_dir=root / dest)
tokenizer = Path(os.environ["TH_PI_TOKENIZER"])
if not tokenizer.is_file():
    source = hf_hub_download("google/paligemma-3b-pt-224", "tokenizer.model")
    shutil.copyfile(source, tokenizer)
PY

(
  cd "$TH_PROJECT"
  sha256sum -c <<'EOF'
877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae  cosine-pilot/pi05-libero/runtime/checkpoint/model.safetensors
9485595f1d670a7f1993c33b2c56b8b0a198aa3f36bf97b97f80ee3841c8f92b  groot/n16/checkpoints/libero/model-00001-of-00002.safetensors
0b4bb656e342e4a4906482c353a3f735ebb41be2c4257ce58d0a169df05b7d0e  groot/n16/checkpoints/libero/model-00002-of-00002.safetensors
EOF
  printf '%s  %s\n' 8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6 \
    "$TH_PI_TOKENIZER" | sha256sum -c -
) | tee "$TH_OUT/logs/checkpoint-verification.txt"

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export NO_ALBUMENTATIONS_UPDATE=1
```

## 5. 실행 디렉터리 준비와 사전 검증

### 5.1 5090 공개본에서 필요한 코드와 맵 가져오기

아래 블록은 `$TH_OUT`에 13개 작업을 쓰는 포팅용 러너를 만든다. 공개 원본은 그대로 두고 로컬 사본만 바꾼다. 이식 범위는 모델·임계값 목록, 초기 상태 개수, 로컬 토크나이저 경로, 지연시간 입력 디렉터리다. 모델 forward와 타이머 경계는 그대로 사용한다.

```bash
python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

base = Path(os.environ["TH_REPO"]) / "Threshold_based/5090"
project = Path(os.environ["TH_PROJECT"])
out = Path(os.environ["TH_OUT"])
rep = base / "reproduction"
lower = base / "additional_th084_th078"
driver = lower / "reproduction/th-cosine-5090-084-078"
pair_specs = {"pi-libero": (10, 18), "gr00t-libero": (4, 32)}
groups = (
    (base, ("0.98", "0.96", "0.94")),
    (base / "additional_th092_th090", ("0.92", "0.90")),
    (base / "additional_th088_th086", ("0.88", "0.86")),
    (lower, ("0.84", "0.82", "0.80", "0.78")),
)
counts = {
    "pi-libero": (157, 212, 231, 247, 256, 264, 265, 277, 278, 283, 288),
    "gr00t-libero": (47, 81, 105, 119, 130, 138, 145, 147, 158, 164, 169),
}
thresholds = tuple(th for _, values in groups for th in values)

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected reference source: {old}")
    return text.replace(old, new, 1)

def write(dest, text):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")

for name in ("cosine_pilot.py", "robocasa24.json"):
    shutil.copyfile(rep / name, project / name)
# runner.py imports the shared RoboCasa task list even when only LIBERO is selected.
groot = project / "groot/n16"
groot.mkdir(parents=True, exist_ok=True)
for name in ("execution.py", "reuse.py", "simulation.py", "sim_env.py", "measure_latency.py"):
    shutil.copyfile(rep / "groot/n16" / name, groot / name)

pi_path = Path("cosine-pilot/pi05-libero/run.py")
pi_text, edits = re.subn(r"^TOKENIZER = .*?$", 'TOKENIZER = os.environ["TH_PI_TOKENIZER"]',
                        (rep / pi_path).read_text(), flags=re.M)
if edits != 1:
    raise ValueError("Unexpected tokenizer binding")
write(project / pi_path, pi_text)

text = (driver / "runner.py").read_text()
text = replace_once(text, 'TH_G_EXT = ("0.84", "0.82", "0.80", "0.78")', f"TH_G_EXT = {thresholds!r}")
text = replace_once(text, "product(tasks, (20, 21) if profile else range(10))",
                    "product(tasks, (20, 21) if profile else (0,))")
text = replace_once(text, '    "gr00t-robocasa": (4, 32, TH_G),\n    "xiaomi-robocasa": (5, 36, TH_X),\n', "")
write(out / "runner.py", text)

text = (driver / "time_5090.py").read_text()
text = replace_once(text, "len(jobs) != 130", "len(jobs) != 13")
text = replace_once(text, "all 130 eval episodes", "all 13 Thor eval episodes")
write(out / "time_5090.py", text)

text = (driver / "component/measure_component.py").read_text()
text = replace_once(text, 'NATIVE = PROJECT / "th-cosine-native-results"', "NATIVE = EXTENSION")
modes = ("dense", *(f"th{th}" for th in thresholds))
text = replace_once(text, 'CONDITIONS = dict.fromkeys(("th0.84", "th0.82", "th0.80", "th0.78"), EXTENSION)',
                    f"CONDITIONS = dict.fromkeys({modes!r}, EXTENSION)")
write(out / "component/measure_component.py", text)

published = json.loads((lower / "plan.json").read_text())
expected = {pair: [job for job in published[pair]["eval"] if job["init"] == 0] for pair in pair_specs}
assert all(len(jobs) == 13 for jobs in expected.values())
write(out / "expected_eval.json", json.dumps(expected, indent=2) + "\n")

map_index = {}
for folder, values in groups:
    manifest = json.loads((folder / "artifact_manifest.json").read_text())
    for pair, (steps, layers) in pair_specs.items():
        for th in values:
            rel = Path(pair) / "maps" / f"th{th}.json"
            data = (folder / rel).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            entry = manifest["files"][rel.as_posix()]
            if (digest, len(data)) != (entry["sha256"], entry["bytes"]):
                raise ValueError(f"Map digest or size mismatch: {rel}")
            obj = json.loads(data)
            cells = obj["plan"]
            wanted = counts[pair][thresholds.index(th)]
            if (obj["pair"], obj["steps"], obj["layers"], str(obj["threshold"]), len(cells)) != (
                pair, steps, layers, th, wanted
            ):
                raise ValueError(f"Map identity mismatch: {rel}")
            if len({tuple(cell) for cell in cells}) != wanted or any(
                not (0 < step < steps and 0 <= layer < layers and branch in ("attn", "mlp"))
                for step, layer, branch in cells
            ):
                raise ValueError(f"Invalid map cell: {rel}")
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            map_index[rel.as_posix()] = {
                "source": (folder / rel).relative_to(base.parents[1]).as_posix(),
                "sha256": digest, "reused_cells": wanted,
            }
assert len(map_index) == 22
write(out / "map-index.json", json.dumps(map_index, indent=2) + "\n")
PY

"$TH_GR_PY" "$TH_OUT/runner.py" plan > "$TH_OUT/plan.json"
python3 - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["TH_OUT"])
plan = json.loads((root / "plan.json").read_text())
expected = json.loads((root / "expected_eval.json").read_text())
assert set(plan) == set(expected)
for pair, jobs in expected.items():
    assert plan[pair]["eval"] == jobs and len(jobs) == 13
    assert len(plan[pair]["thresholds"]) == 11
    assert len({(job["suite"], job["task"]) for job in jobs}) == 13
    assert {job["init"] for job in jobs} == {0}
assert sum(len(plan[p]["eval"]) * (1 + len(plan[p]["thresholds"])) for p in plan) == 312
print("2 models, 12 conditions, 13 task IDs each, 312 rollouts")
PY
```

정상 실행에서 `runner.py eval`은 이제 조건마다 정확히 13개만 선택한다. 기존 130개 작업에서 단순히 `--limit 13`을 걸면 여러 init이 섞인다. 디버그용 한 에피소드만 선택할 경우에는 정확한 ID를 `--only`로 전달한다.

### 5.2 정책별 실행 함수와 GPU 단독 사용

다음 함수를 실행 셸에서 정의한다. 셸을 재시작할 때는 같은 환경변수와 `TH_OUT`을 사용한다. GR00T 라이브러리 경로는 GR00T subprocess 안에서만 활성화한다. 새 Thor 실행 경로를 쓰고, 재개 전에 기존 장비·런타임·맵 해시가 이번 실행과 일치하는지 확인한다.

```bash
thor_py() (
  pair="$1"; shift
  gr_root="$TH_PROJECT/groot/n16"
  if [[ "$pair" == pi-libero ]]; then
    export PYTHONPATH="$TH_PROJECT/source/3FLOOR/thor:$gr_root"
    exec "$TH_PI_PY" -u "$@"
  fi
  [[ "$pair" == gr00t-libero ]] || exit 2
  export PATH="$(dirname "$TH_GR_PY"):$PATH"
  source "$gr_root/upstream/scripts/activate_thor.sh" >&2
  export PYTHONPATH="$gr_root/upstream:$gr_root"
  exec "$TH_GR_PY" -u "$@"
)

# 한 셸이 측정 구간을 끝까지 가진다.
exec 9>"$TH_PROJECT/thor-gpu.lock"
flock -n 9
```

GPU를 공유하는 다른 정책, 모델 로딩 작업과 렌더링 워크로드를 정리하고 한 번에 정책 한 개와 시뮬레이터 한 개를 사용한다. 시작과 종료에 `sudo nvpmodel -q --verbose` 및 `sudo jetson_clocks --show`의 출력, GPU ID, 온도, 냉각과 전원 조건을 남긴다. 보드 부하를 기록한다면 측정 세션 전반에 동일하게 `tegrastats --interval 1000 --logfile "$TH_OUT/logs/tegrastats.log"`를 사용하고, 실행한 모니터의 PID로 종료한다. 부하 기록과 GPU 상태 조회는 측정 함수의 start–stop 사이에 배치하지 않는다. [Thor 전력·클록 관리](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonThor.html) · [NVIDIA tegrastats](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)

기존 `measure_latency.py::assert_isolated`는 `nvidia-smi -i 0 -q -x`의 프로세스 표를 사용한다. Thor에서 명령과 표가 지원되는지 아래에서 확인한다. 목록을 볼 수 없는 설치라면 전용 Thor 세션을 확보하고, 담당자가 해당 설치에서 사용 가능한 프로세스 확인 및 tegrastats 검증으로 격리를 확인한 뒤 **두 타이밍 스크립트가 공동 호출하는 함수 한 곳**에 반영한다. 검사 가능 여부와 방법을 결과 메타데이터에 기록한다. `torch.cuda.get_device_properties(0).uuid`가 제공되지 않는 스택에서는 세 러너가 공통으로 쓰는 식별자를 정하고 동일 장비 보장을 검증한 후 측정한다.

### 5.3 스모크 테스트와 시작 기준

1. 모델별로 Python·Torch·transformers·CUDA·GPU ID·BF16을 기록한다. π는 Gemma에 `_gated_residual`이 있고, GR은 transformers 4.51.3 및 FlashAttention을 실제로 실행하는지 확인한다.
2. BF16 GEMM 및 CUDA 이벤트 타이머 한 쌍을 실행한다. GR00T에서는 별도 BF16 FlashAttention forward 후 CUDA 동기화까지 성공시킨다.
3. 모델별로 별도 `$TH_OUT/smoke`에 `libero_spatial_t00_i00`의 dense와 0.78을 한 번씩 실행한다. 모델 초기화, EGL 카메라 영상, 초기 상태, 정상 noise 생성, 유한한 `(10,7)` 액션이 확인돼야 한다. GR은 호출의 실제 재사용 칸 수, π는 빈 wrapper와 stock 출력의 비트 일치 검사까지 확인한다. 스모크 기록은 정식 312회에 합산하지 않는다.
4. 스모크에서 이미지와 state가 정상인데 에피소드가 최종적으로 실패할 수 있다. 이는 실행 장애와 구별한다. 체크포인트, dtype, EGL, FlashAttention, 입력 차원 또는 맵이 틀리면 수정 후 실측을 시작한다.

```bash
nvidia-smi -i 0 -q -x > "$TH_OUT/logs/nvidia-smi-preflight.xml"
for pair in pi-libero gr00t-libero; do
  thor_py "$pair" - <<'PY'
import torch, transformers
p = torch.cuda.get_device_properties(0)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
print(torch.__version__, torch.version.cuda, transformers.__version__,
      p.name, torch.cuda.get_device_capability(), getattr(p, "uuid", None))
a = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record()
out = a @ a
e.record()
torch.cuda.synchronize()
assert torch.isfinite(out).all() and s.elapsed_time(e) > 0
PY
  mkdir -p "$TH_OUT/smoke/$pair"
  cp -a "$TH_OUT/$pair/maps" "$TH_OUT/smoke/$pair/"
  for mode in dense th0.78; do
    thor_py "$pair" "$TH_OUT/runner.py" eval --pair "$pair" \
      --out "$TH_OUT/smoke" --condition "$mode" --only libero_spatial_t00_i00
  done
done
thor_py gr00t-libero - <<'PY'
import torch
from flash_attn import flash_attn_func
a = torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
y = flash_attn_func(a, a, a, dropout_p=0.0)
torch.cuda.synchronize()
assert y.shape == a.shape and torch.isfinite(y).all()
PY
```

## 6. 정식 실험 순서

순서와 배치 크기를 각 모델에서 유지한다. 정책은 eager, batch 1로 사용한다. π wrapper의 옵션은 `compile_mode=None`과 `exact_opts=None`이다. GR00T에서는 `ctrl.configure(4, plan)`과 호출별 `ctrl.begin(seed)`를 유지한다. 양쪽 모두 기존 코드가 설정하는 수치 옵션을 로그에 남긴다. 컴파일, 양자화, 추가 최적화나 다른 denoising step은 별도 실험이다.

### A. 폐루프 롤아웃 312회

각 모델에서 dense를 먼저 실행한다. `runner.py`는 dense의 첫 관측을 `latency_inputs/<episode_id>.npz`에 자동 저장한다. 맵 조건은 같은 초기 상태와 seed로 환경을 reset한다. 성공·실패·환경 길이·관측 해시와 호출별 진단용 wall time을 모두 기록한다.

```bash
for pair in pi-libero gr00t-libero; do
  thor_py "$pair" "$TH_OUT/runner.py" eval \
    --pair "$pair" --out "$TH_OUT" --shard 0/1 --all-conditions \
    2>&1 | tee -a "$TH_OUT/logs/$pair-rollout.log"
done
```

정상 종료의 기대치는 모델마다 `eval/dense` 13개와 각 `eval/th0.xx` 13개다. 총 312개 JSON과 dense NPZ 26개를 확인한다. 정상 완료한 성공·실패 기록은 그대로 두고 실행 오류만 동일 키로 재개한다. 전력 조건이나 런타임이 바뀐 경우에는 별도 결과 디렉터리를 쓴다.

### B. 동일 입력에서 E2E 지연시간

각 모델의 13개 dense 초기 관측을 **같은 순서와 seed**로 12조건에 재생한다. 조건마다 첫 관측 워밍업 3회를 집계에서 제외한다. 매 샘플의 측정 시작 전에 CUDA를 동기화하고 raw 관측의 정책 전처리, 노이즈/컨트롤러 준비, 추론, 실행될 액션 10개의 후처리·CPU 반환을 마친 뒤 CUDA를 한 번 더 동기화한다. 타이머는 `perf_counter_ns()`를 사용한다. 파일 읽기, 정책 reset, 환경 reset·렌더링·stepping과 프로세스 간 IPC는 측정 구간 밖에 둔다.

```bash
for pair in pi-libero gr00t-libero; do
  thor_py "$pair" "$TH_OUT/time_5090.py" --pair "$pair" --out "$TH_OUT" \
    2>&1 | tee -a "$TH_OUT/logs/$pair-e2e.log"
  thor_py "$pair" "$TH_OUT/runner.py" report --pair "$pair" --out "$TH_OUT" \
    > "$TH_OUT/logs/$pair-report.json"
done
```

시간이 끊겼다면 `--condition th0.82 th0.80`처럼 **누락된 조건만** 전달해 재생한다. 측정한 조건은 `latency/<condition>.json`에 원시 샘플 13개와 장비, 입력·맵 해시를 기록한다. `runner.py report`는 E2E 12조건이 모두 준비된 뒤 모델별 `summary.csv`와 `by_task.csv`를 만든다.

### C. 동일 입력에서 action Transformer 구간

E2E와 별도 패스에서 스텝별 CUDA 이벤트 쌍을 같은 스트림에 기록한다. 스텝 내부에서 별도 동기화를 넣지 않고 호출을 모두 계산한 후 이벤트 시간을 읽는다. 각 정책 호출에서 스텝별 구간을 먼저 합산한 뒤 **13개 합계의 P50·P90**을 구한다.

| 모델 | 측정 경계 |
|---|---|
| GR00T N1.6 | `policy.model.action_head.model.forward` 4회. action DiT의 timestep 인코딩, 32개 블록과 내부 최종 정규화·투영을 포함한다. VLM, 외부 action encoder·decoder와 Euler 업데이트는 구간 밖에 있다. |
| π0.5 | `pi05_reuse_map._expert_forward` 10회. RoPE, Gemma expert 18개 층과 마지막 정규화를 포함한다. PaliGemma prefix, suffix 입력·시간 임베딩, 마스크 준비, 외부 액션 출력 투영과 Euler 업데이트는 구간 밖에 있다. |

```bash
for pair in pi-libero gr00t-libero; do
  thor_py "$pair" "$TH_OUT/component/measure_component.py" --pair "$pair" \
    2>&1 | tee -a "$TH_OUT/logs/$pair-component.log"
done
```

모델별 `component/<pair>/<condition>.json`의 샘플은 같은 Thor 실행의 E2E 샘플과 관측·seed·액션 해시가 일치해야 한다. 지연시간 레코드의 `step_ms` 길이는 π 10, GR 4다. 별도 패스로 수집한 action P50과 E2E P50의 차이를 다른 모듈의 독립 시간으로 해석할 때는 표본과 경계의 차이를 함께 설명한다.

## 7. 완결 검증, 집계, 보존

### 7.1 검증 게이트

| 검사 | 완료 조건 |
|---|---|
| 설계 행렬 | `map-index.json`의 22개 맵, `plan.json`의 2개 모델 × 12개 조건 × 13개 작업. 키는 `(pair, condition, episode_id)`로 귀속한다. |
| 롤아웃 | 각 키의 JSON 1개. 모델당 156개, 전체 312개. 실제 계획의 `job`, `condition`, 맵 SHA, 정책 기본 step 수, 성공 여부와 env step을 검증한다. |
| 초기 상태 | 같은 모델·태스크에서 dense와 각 맵의 초기 state·지시문·관측 해시가 일치하는지 대조한다. 픽셀 해시만 다를 경우 두 기록을 보존하고 원인을 기록한다. 동일 조건에서 정해진 장비·환경으로 한 번 재검증할 경우에는 관측·첫 액션 일치를 채택 기준으로 삼고 성공 여부는 채택 기준에서 제외한다. |
| E2E와 action | 각각 24개 조건 JSON × 13샘플. 관측, seed, action 해시, 입력 manifest SHA 및 하드웨어 식별자가 재생 내에서 일치한다. 시간은 유한한 양수이며 action의 합계는 `sum(step_ms)`와 일치한다. |
| 독립 실행 | 측정 사이의 GPU 격리와 전력·클록·온도 상태를 확인한다. 시뮬레이터/파일 I/O가 핵심 타이머 경계에 들어갔는지 확인한다. |

아래 확인은 13개 키의 누락·중복과 맵 해시·타이밍 짝 불일치를 잡는다. `runner.py report`와 함께 실행하면 최종 비교용 `summary.csv`, `paired_task_latency.csv`, `component_by_step.csv`도 만든다.

```bash
python3 - <<'PY'
import csv, hashlib, json, math, os
from pathlib import Path

out = Path(os.environ["TH_OUT"])
def load(path):
    return json.loads(path.read_text())

def percentile(values, q):
    ordered = sorted(values)
    rank = q * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (rank - low) * (ordered[high] - ordered[low])

def write_csv(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

plan = load(out / "plan.json")
map_index = load(out / "map-index.json")
assert len(map_index) == 22
totals = [0, 0, 0]
summary, by_task, by_step = [], [], []
for pair, spec in plan.items():
    work = out / pair
    expected = {job["id"]: job for job in spec["eval"]}
    assert len(expected) == 13
    modes = ["dense", *[f"th{v}" for v in spec["thresholds"]]]
    assert {p.name for p in (work / "eval").iterdir() if p.is_dir()} == set(modes)
    assert {p.stem for p in (work / "latency_inputs").glob("*.npz")} == set(expected)
    assert {p.stem for p in (work / "latency").glob("*.json")} == set(modes)
    assert {p.stem for p in (out / "component" / pair).glob("*.json")} == set(modes)
    runtime = None
    input_manifest = None
    for mode in modes:
        maps = None if mode == "dense" else map_index[f"{pair}/maps/{mode}.json"]["sha256"]
        if maps is not None:
            assert hashlib.sha256((work / "maps" / f"{mode}.json").read_bytes()).hexdigest() == maps
        files = {p.stem:p for p in (work / "eval" / mode).glob("*.json")}
        assert set(files) == set(expected)
        episodes = {id_:load(file) for id_,file in files.items()}
        for id_, row in episodes.items():
            assert row["job"] == expected[id_] and row["condition"] == mode and row["map_sha256"] == maps
            assert type(row["success"]) is bool
        e2e = load(work / "latency" / f"{mode}.json")
        component = load(out / "component" / pair / f"{mode}.json")
        steps = 10 if pair == "pi-libero" else 4
        runtime_keys = ("hostname", "gpu_uuid", "torch_version", "cuda_version")
        fingerprint = tuple(e2e[key] for key in runtime_keys)
        if mode == "dense":
            runtime = fingerprint
            input_manifest = e2e["input_manifest_sha256"]
            dense_episodes = episodes
        assert fingerprint == runtime
        for obj in (e2e, component):
            assert (obj["pair"], obj["condition"], obj["map_sha256"], obj["steps"]) == (pair, mode, maps, steps)
            assert tuple(obj[key] for key in runtime_keys) == runtime
            assert obj["input_manifest_sha256"] == input_manifest
            assert obj["batch_size"] == 1 and obj["warmups"] == 3
            assert len(obj["samples"]) == 13 and {s["episode_id"] for s in obj["samples"]} == set(expected)
        component_samples = {s["episode_id"]:s for s in component["samples"]}
        prior = {s["episode_id"]:s for s in e2e["samples"]}
        if mode == "dense":
            dense_times = prior
            dense_components = component_samples
        obs_mismatches = 0
        for id_, s in component_samples.items():
            a = prior[id_]
            episode = episodes[id_]
            reference = dense_episodes[id_]
            assert tuple(episode[key] for key in runtime_keys) == runtime
            assert episode["initial_state"] == reference["initial_state"]
            assert episode["instruction"] == reference["instruction"]
            assert a["initial_observation_sha256"] == reference["initial_observation"]
            if episode["initial_observation"] == reference["initial_observation"]:
                assert a["action_sha256"] == episode["first_action_sha256"]
            else:
                obs_mismatches += 1
            for key in ("initial_observation_sha256", "noise_seed", "action_sha256"):
                assert s[key] == a[key]
            assert s["noise_seed"] == expected[id_]["seed"] * 1000
            assert math.isfinite(a["policy_ms"]) and a["policy_ms"] > 0
            assert len(s["step_ms"]) == steps and all(math.isfinite(t) and t > 0 for t in s["step_ms"])
            assert math.isclose(sum(s["step_ms"]), s["component_ms"], rel_tol=0, abs_tol=1e-6)
            job = expected[id_]
            by_task.append(dict(pair=pair, condition=mode, episode_id=id_, suite=job["suite"], task=job["task"],
                                init=job["init"], seed=job["seed"], success=int(episode["success"]),
                                env_steps=episode["steps_env"], policy_calls=episode["calls"],
                                e2e_ms=a["policy_ms"], component_ms=s["component_ms"],
                                e2e_saved_ms=dense_times[id_]["policy_ms"] - a["policy_ms"],
                                component_saved_ms=dense_components[id_]["component_ms"] - s["component_ms"]))
        e2e_values = [v["policy_ms"] for v in prior.values()]
        comp_values = [v["component_ms"] for v in component_samples.values()]
        e2e_p50, comp_p50 = percentile(e2e_values, .5), percentile(comp_values, .5)
        if mode == "dense":
            dense_e2e_p50, dense_comp_p50 = e2e_p50, comp_p50
        summary.append(dict(pair=pair, condition=mode, n=13, success=sum(r["success"] for r in episodes.values()),
                            reused_cells=e2e["reused_cells_per_call"], initial_observation_mismatches=obs_mismatches,
                            e2e_p50_ms=e2e_p50, e2e_p90_ms=percentile(e2e_values, .9),
                            action_p50_ms=comp_p50, action_p90_ms=percentile(comp_values, .9),
                            e2e_speedup_vs_dense=dense_e2e_p50 / e2e_p50,
                            action_speedup_vs_dense=dense_comp_p50 / comp_p50,
                            e2e_reduction_pct=100 * (1 - e2e_p50 / dense_e2e_p50),
                            action_reduction_pct=100 * (1 - comp_p50 / dense_comp_p50)))
        for step in range(steps):
            values = [v["step_ms"][step] for v in component_samples.values()]
            by_step.append(dict(pair=pair, condition=mode, step=step, n=13,
                                p50_ms=percentile(values, .5), p90_ms=percentile(values, .9)))
        totals[0] += len(episodes)
        totals[1] += len(e2e["samples"])
        totals[2] += len(component["samples"])
assert totals == [312, 312, 312], totals
assert (len(summary), len(by_task), len(by_step)) == (24, 312, 168)
write_csv("summary.csv", summary)
write_csv("paired_task_latency.csv", by_task)
write_csv("component_by_step.csv", by_step)
print(f"Verified rollouts={totals[0]}, E2E={totals[1]}, action={totals[2]}")
PY
```

### 7.2 표, 그래프, 재현 자료

- 모델·조건마다 `n=13`, 재사용 칸, 성공 **정수/13**, E2E P50·P90, action P50·P90, dense 대비 배속·감소율을 보고한다. 배속은 `dense P50 / condition P50`, 감소율은 `1 - condition P50 / dense P50`이다.
- 태스크별 표에 suite, task, init, seed, 결과, 환경 길이, 정책 호출 수, E2E ms, action ms, dense 대비 같은 관측의 두 차이를 둔다. 모드 간 궤적이 갈라진 뒤 폐루프의 두 호출을 시간 인덱스만으로 짝짓지 않는다. 폐루프 전체 호출 지연시간을 부록으로 보고할 때는 호출 수와 가중 기준도 함께 기록한다.
- P90은 조건당 13표본에서 나온 기술 통계다. 5090과 직접 비교할 때는 공개 raw latency JSON을 같은 13개 `init=0` ID로 잘라 관측 해시와 노이즈 시드를 대조한다. 해시가 다른 건수를 기록하고 공통 입력으로 비교할 수 있는 결과와 구별한다. 장비 간 차이는 관측·토크나이저·pinned 체크포인트·스택 차이와 함께 해석한다. 액션 해시 일치는 동일 Thor 세션 안에서 검증한다.
- 결과 폴더에 `plan.json`, `map-index.json`, 에피소드·지연시간·action 원자료, 집계 CSV, 환경·전력·온도 로그, 체크포인트와 코드 리비전, 사용한 로컬 수정 diff 및 SHA-256을 보존한다. 첫 관측 NPZ는 재실행에 필요하므로 내부 NVMe에 보존한다. 공유본에는 필요에 따라 검증 해시와 manifest를 넣는다.
- CoCo 도표는 모델별 E2E P50·P90 및 action P50·P90, dense 대비 속도, 13개 태스크 paired difference를 우선한다. 기존 도표의 130샘플 가정은 13샘플에 맞춰 수정한다. PNG와 PDF를 만들고 글꼴을 대체했으면 실제 글꼴을 기록한다. [기존 CoCo 예시](../5090/additional_th084_th078/figures/) · [스타일 구현](../5090/reproduction/coco_style.py)

### 7.3 진행 확인과 장애 대응

별도 셸에 동일한 `TH_OUT`을 설정한 뒤 현재 누적량을 확인한다. 스모크 폴더를 포함하지 않는다.

```bash
for pair in pi-libero gr00t-libero; do
  printf '%s rollouts ' "$pair"
  { if [[ -d "$TH_OUT/$pair/eval" ]]; then find "$TH_OUT/$pair/eval" -mindepth 2 -maxdepth 2 -name '*.json'; fi; } | wc -l
  printf '%s E2E ' "$pair"
  { if [[ -d "$TH_OUT/$pair/latency" ]]; then find "$TH_OUT/$pair/latency" -maxdepth 1 -name '*.json'; fi; } | wc -l
  printf '%s action ' "$pair"
  { if [[ -d "$TH_OUT/component/$pair" ]]; then find "$TH_OUT/component/$pair" -maxdepth 1 -name '*.json'; fi; } | wc -l
done
```

진행 로그는 `$TH_OUT/logs/<pair>-rollout.log`, `<pair>-e2e.log`, `<pair>-component.log`에서 본다. 예상 시간은 스모크의 모델별 한 에피소드 wall time과 정책 초기화 시간을 기록한 후 새로 산정한다. 순차 실행이며 롤아웃 길이는 성공·환경 horizon에 따라 달라진다.

| 증상 | 먼저 확인할 항목 |
|---|---|
| HF 403 또는 offline cache miss | PaliGemma 라이선스 승인, pinned snapshot·tokenizer 파일, `HF_HOME`과 offline 설정 전의 다운로드. |
| π Gemma adaRMS·키 로딩 오류 | 실제 import된 transformers fork 경로·커밋, safetensors SHA, tied alias 복구 및 tokenizer 동등성 검사. |
| GR FlashAttention/CUDA 오류 | ARM64 wheel, Torch/CUDA ABI, NVIDIA Thor 런타임 라이브러리, BF16 kernel 및 transformers 4.51.3. |
| LIBERO reset/EGL 오류 | `LIBERO_CONFIG_PATH/config.yaml`의 경로, 같은 pinned 자산, GPU 렌더링 접근 및 두 카메라. |
| 13개 관측/12조건 불일치 | `plan.json`과 `expected_eval.json` 대조, `init==0` 적용, 누락된 dense NPZ, 맵 경로와 조건 이름. 이전 5090 출력의 혼입 여부. |
| 전력 모드 변경·thermal throttling·동시 워크로드 | 장비 상태와 해당 시간대를 보존하고 조건 비교가 가능한 동일한 세션에서 재측정한다. 기존 기록을 진단용으로 남긴다. |
