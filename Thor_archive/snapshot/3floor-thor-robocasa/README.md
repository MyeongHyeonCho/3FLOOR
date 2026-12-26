# H100 · GR00T N1.6 / Xiaomi-Robotics-1 · RoboCasa Kitchen 24

이 패키지는 H100에 이미 내려받은 두 모델로 코사인 임계값 실험을 실행하는 데 필요한 5090 측의 어댑터와 공통 측정 코드를 제공한다. 첨부 런북의 H100용 러너를 `runner.py`로 넣었다. 정책 체크포인트, 주방 메시·텍스처, Python 환경은 H100에 준비한 것을 사용한다.

패키지 파일과 외부 체크섬은 같은 Git 리비전에서 받는다. [아카이브](H100-adapters.tar.gz) · [SHA-256](H100-adapters.tar.gz.sha256)

## 1. 내려받아 새 디렉터리에 풀기

GitHub `MyeongHyeonCho/3FLOOR`의 `Threshold_based/H100/bootstrap/`에서 실행한다. 아래 명령은 다운로드할 때의 `main` 커밋을 고정한다.

```bash
set -euo pipefail
: "${TH_PROJECT:?원하는 H100의 비어 있는 실험 디렉터리 절대경로를 export 하세요}"
mkdir -p "$TH_PROJECT"
test -z "$(ls -A "$TH_PROJECT")"
cd "$TH_PROJECT"
repo=https://github.com/MyeongHyeonCho/3FLOOR.git
rev=$(git ls-remote "$repo" refs/heads/main | awk '{print $1}')
test -n "$rev"
base="https://raw.githubusercontent.com/MyeongHyeonCho/3FLOOR/$rev/Threshold_based/H100/bootstrap"
curl -fLsS "$base/H100-adapters.tar.gz" -o H100-adapters.tar.gz
curl -fLsS "$base/H100-adapters.tar.gz.sha256" -o H100-adapters.tar.gz.sha256
sha256sum -c H100-adapters.tar.gz.sha256
tar -xzf H100-adapters.tar.gz
sha256sum -c SHA256SUMS
```

## 2. 기존 체크포인트와 소스 연결

```bash
: "${TH_GR_CKPT:?GR00T-N1.6-3B snapshot 절대경로}" "${TH_XR_CKPT:?Xiaomi-Robotics-1-RoboCasa snapshot 절대경로}"
mkdir -p groot16-robocasa/checkpoints
ln -s "$(realpath "$TH_GR_CKPT")" groot16-robocasa/checkpoints/GR00T-N1.6-3B
ln -s "$(realpath "$TH_XR_CKPT")" xiaomi/ckpt
python3 verify_checkpoints.py
python3 prepare_sources.py
python3 prepare_sources.py --verify
```

`sources.json`은 모든 공개 소스 URL, 커밋, 로컬 경로와 가중치·프로세서 SHA-256을 기록한다. `prepare_sources.py`는 6개 소스를 지정한 경로에 가져오고 GR00T 정책에 동일 노이즈용 패치를 적용한다. 기존 checkout의 커밋이나 수정 내용이 충돌하면 해당 경로를 표시하고 중지한다. 이미 정확한 checkout이 있다면 해당 디렉터리를 소스 경로에 배치하고 `--verify`로 검증할 수 있다. 패치는 `patches/gr00t-n16-paired-noise.patch`다.

| 구성 | 리비전 |
|---|---|
| GR00T 정책 소스 / 체크포인트 | `ead52833afbbf4243f8cd5e7664f48a94de03b19` / `nvidia/GR00T-N1.6-3B@d0814e7ecb19202e7c8468b46098b0b7ef3a6d61` |
| GR00T Kitchen harness / RoboCasa 포크 | `9b37aa1ce69c73c6d165233fa88128283bba4508` / `d89d481ce9c76da7f179466981676e268aa842e5` |
| Xiaomi 소스 / 체크포인트 | `0dd7aef8dc87296246aae812a1f59ccb708e5546` / `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa@82b7c2210c1a39fca4a87e681cffbbed134ccde0` |
| Xiaomi RoboCasa v0.2 / 공동 robosuite | `756598a5be52e052339bb2d957426e39015c2afb` / `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` |

## 3. 환경과 시뮬레이터

H100에서 준비한 정책·시뮬레이터 세 인터프리터의 절대 경로를 설정한다. 기존 환경에서 작동한 버전은 다음과 같다.

| 역할 | 주요 패키지 |
|---|---|
| `TH_GR_PY` | Python 3.12, torch 2.9.0+cu128, torchvision 0.24.0+cu128, FlashAttention 2.8.3, **실제 import되는** transformers 4.51.3, tokenizers 0.21.4. 고정한 `groot/n16/upstream`의 프로젝트 의존성을 사용한다. |
| `TH_XR_PY` | Python 3.12, torch 2.8.0+cu128, torchvision 0.23.0+cu128, FlashAttention 2.8.3, transformers 4.57.1. 고정한 Xiaomi 소스의 `docs/DEPLOYMENT.md`를 따른다. |
| `TH_ROBO_PY` | Python 3.10, MuJoCo 3.2.6, torch 2.7.0+cu128, torchvision 0.22.0+cu128, transformers 4.57.1. 양쪽 Kitchen simulator에서 NumPy 1.23.5, SciPy 1.11.4, Numba 0.56.4, llvmlite 0.39.1을 사용했다. GR00T simulator는 gymnasium 0.29.1을 우선 import한다. |

다른 플랫폼의 compiled overlay를 바로 복사하면 ABI가 달라질 수 있다. `environment/*.txt`는 각 추가 overlay에 실제 설치됐던 공개 배포 패키지 버전 목록이다. 기존 H100 기본 환경의 의존성을 갖춘 후 다음처럼 해당 인터프리터에 맞는 파일을 받을 수 있다. 기본 환경에 같은 패키지가 이미 설치돼 있다면 중복 설치를 생략할 수 있다. FlashAttention은 각 정책용 **Torch/CUDA 버전 및 sm_90**과 맞아야 한다.

```bash
: "${TH_GR_PY:?GR00T policy python}" "${TH_XR_PY:?Xiaomi policy python}" "${TH_ROBO_PY:?Kitchen simulator python}"
export TH_GR_PY TH_XR_PY TH_ROBO_PY
"$TH_GR_PY" -m pip install --no-deps --target groot/n16/cache/overlay -r environment/gr-policy-overlay.txt
"$TH_ROBO_PY" -m pip install --no-deps --target xiaomi/sim-overlay -r environment/kitchen-sim-overlay.txt
"$TH_ROBO_PY" -m pip install --no-deps --target groot16-robocasa/cache/sim-overlay -r environment/gr-sim-overlay.txt
```

두 simulator checkout의 `robocasa/models/assets/` 아래에서 각 커밋의 XML과 함께 메시·텍스처가 읽혀야 한다. 5090의 절대 심볼릭 링크를 가져오면 H100 경로와 맞지 않는다. 기존 H100에 호환되는 동일 legacy Kitchen assets가 있으면 필요한 파일을 해당 checkout에서 읽도록 배치한다. 새로 받을 경우 공식 다운로드 도구는 각 checkout의 에셋 디렉터리에 쓴다. 기존의 각 checkout 전용 XML은 보존한다.

```bash
sim_lib="$(dirname "$TH_ROBO_PY")/../lib"
for rc in "$PWD/xiaomi/sim-source" "$PWD/groot16-robocasa/upstream/external_dependencies/robocasa"; do
  PYTHONPATH="$PWD/xiaomi/sim-overlay:$rc:$PWD/xiaomi/robosuite-src" \
  LD_LIBRARY_PATH="$sim_lib:${LD_LIBRARY_PATH:-}" \
    "$TH_ROBO_PY" -m robocasa.scripts.download_kitchen_assets
done
```

할당된 GPU에 맞게 `CUDA_VISIBLE_DEVICES` 및 `MUJOCO_EGL_DEVICE_ID`를 설정한 후, 같은 Bash 세션에서 진행한다. 아래 명령은 GPU 종류, 실제 BF16 FlashAttention CUDA 호출, Xiaomi의 3카메라 렌더링, 그리고 두 정책의 단일 실제 롤아웃을 확인한다. GR00T simulator는 전용 Gym 포크를 사용한다. 각 smoke 롤아웃은 별도 출력 디렉터리에 둔다.

```bash
source h100_env.sh
sim_lib="$(dirname "$TH_ROBO_PY")/../lib"
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv
for py in "$TH_GR_PY" "$TH_XR_PY"; do
  "$py" - <<'PY'
import torch
from flash_attn import flash_attn_func
assert torch.cuda.is_bf16_supported()
q = torch.randn((1, 32, 2, 64), device="cuda", dtype=torch.bfloat16)
y = flash_attn_func(q, q, q)
torch.cuda.synchronize()
assert y.shape == q.shape and torch.isfinite(y).all()
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__, torch.version.cuda)
PY
done
PYTHONPATH="$PWD/xiaomi/sim-overlay:$PWD/xiaomi/sim-source:$PWD/xiaomi/robosuite-src" \
LD_LIBRARY_PATH="$sim_lib:${LD_LIBRARY_PATH:-}" "$TH_ROBO_PY" xiaomi/smoke_sim.py
"$TH_GR_PY" runner.py plan > "$TH_OUT/plan.json"
for pair in gr00t-robocasa xiaomi-robocasa; do
  (export TH_OUT="$TH_PROJECT/smoke-results"; h100_run profile "$pair" --limit 1)
done
```

## 4. 본 실행

실험 대상은 `robocasa24.json`의 PandaOmron Kitchen 24개 태스크다. 같은 태스크의 시드 100·101로 맵을 보정하고 0–9로 평가한다. GR00T는 원래 4스텝의 32층, Xiaomi는 5스텝의 36층이다. 아래 명령은 foreground 실행이며 중단 후 같은 `TH_OUT`에서 재개할 수 있다. 같은 출력에 여러 작업자가 동시에 쓰는 경우에는 전용 분할 스케줄러가 필요하다.

```bash
for pair in gr00t-robocasa xiaomi-robocasa; do
  h100_run profile "$pair"
  h100_run fit "$pair"
done
for pair in gr00t-robocasa xiaomi-robocasa; do
  if [[ $pair == gr00t-robocasa ]]; then
    arms=(dense th0.98 th0.96 th0.94)
  else
    arms=(dense th0.96 th0.94 th0.92 th0.90 th0.88)
  fi
  for arm in "${arms[@]}"; do h100_run eval "$pair" --condition "$arm"; done
  h100_run report "$pair"
done
```

각 조합에 `profile/<episode_id>/{episode.json,samples.csv}` 48세트, GR00T에 맵 3개와 평가 JSON 960개, Xiaomi에 맵 5개와 평가 JSON 1,440개가 생긴다. 결과표는 각 조합의 `summary.csv`와 `by_task.csv`다. H100 러너의 지연시간은 폐루프 정책 호출의 동기화 wall time을 집계한다. GPU·CPU·시뮬레이터 조건을 같이 기록해야 한다. 5090의 별도 고정 관측 replay 지연시간과는 측정 경계가 다르다.

패키지 조립 시 새 디렉터리에서 파일 체크섬, 고정 소스 및 패치 적용 결과, 체크포인트, 24-task manifest를 검증했다. 실제 H100 하드웨어와 렌더링 결과는 수신 측 smoke 실행에서 확인한다.
