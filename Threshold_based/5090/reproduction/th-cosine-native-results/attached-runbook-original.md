# Cosine threshold 기반 action-expert 재사용 실험

이 문서는 **기본 전체 denoising으로 프로파일링 → Th별 고정 맵 생성 → 각 맵의 폐루프 성공률과 추론 지연시간 측정**을 재현하는 실행 지침이다. 40% 같은 MAC 절감 목표는 맵 생성의 입력으로 사용하지 않는다. 각 모델의 체크포인트와 denoising 스케줄을 고정하고, 같은 초기 상태에서 dense 기준선과 각 맵을 짝지어 평가한다.

## 1. 확정 실행 행렬

| 실행 키 | 장소 | 모델 · 벤치마크 | 기본 denoising · 층 | Th | 프로파일링 | 평가 반복 / 조건 | 조건 수 · 총 평가 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pi-libero` | 현재 RTX 5090 서버 | π0.5 · LIBERO | 10 · 18층 | 0.98, 0.96, 0.94 | 13×2 = **26** | 13×10 = **130** | dense + 3맵 · **520** |
| `gr00t-libero` | 현재 RTX 5090 서버 | GR00T N1.6 · LIBERO | 4 · 32층 | 0.98, 0.96, 0.94 | 13×2 = **26** | 13×10 = **130** | dense + 3맵 · **520** |
| `gr00t-robocasa` | H100 서버 | GR00T N1.6 · RoboCasa Kitchen 24 | 4 · 32층 | 0.98, 0.96, 0.94 | 24×2 = **48** | 24×10 = **240** | dense + 3맵 · **960** |
| `xiaomi-robocasa` | H100 서버 | Xiaomi-Robotics-1 · RoboCasa Kitchen 24 | 5 · 36층 | 0.96, 0.94, 0.92, 0.90, 0.88 | 24×2 = **48** | 24×10 = **240** | dense + 5맵 · **1,440** |

- **프로파일링 148회**. 현재 서버 52회, H100 96회. 같은 조합의 모든 Th가 한 번 수집한 dense 프로파일을 공유한다.
- **Th별 맵 14개**. 유일성의 기준은 `(model, benchmark, Th)`다. 두 Th가 우연히 동일한 계획을 내더라도 각각 저장하고 평가한 뒤 중복 여부를 보고한다. 재사용 셀이 0개인 맵도 정상 결과로 보존한다.
- **최종 평가 3,440회**. 맵 적용 2,700회와 새 dense 기준선 740회다. 현재 서버 1,040회, H100 2,400회. 과거 10-step 비교나 1-task 파일럿은 이번 분모에 포함하지 않는다.

## 2. 태스크와 초기 상태

### LIBERO

원본 3FLOOR의 160회는 **Spatial 태스크 0–9 × init 0–9 = 100회**와 **LIBERO-10 태스크 0·8·9 × init 0–19 = 60회**의 합이다. 이번에는 그 **13개 태스크 종류**와 suite별 horizon을 그대로 사용하고, 반복을 요청한 대로 맞춘다. Spatial의 task 0과 LIBERO-10의 task 0은 각각 별도 태스크다. [3FLOOR 원본 에피소드 정의](source/3FLOOR/rollout_eval.py#L37) · [현재 LIBERO 실행기](groot/n16/run_libero.py)

| suite | 태스크 ID | 프로파일링 init | 평가 init | 환경 horizon |
| --- | --- | --- | --- | ---: |
| `libero_spatial` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 | 20, 21 | 0–9 | 280 |
| `libero_10` | 0, 8, 9 | 20, 21 | 0–9 | 520 |

init 20·21과 0–9는 중복이 없다. 현재 서버의 해당 13개 초기 상태 파일에 각 50개가 들어 있어 init 20·21을 직접 지정할 수 있다. 시뮬레이터는 pinned LeRobot `LiberoEnv`, 두 256×256 카메라, relative control, reset 후 10회 안정화, policy 호출당 최대 10개 액션 실행을 유지한다. 에피소드 시드는 `(1000 if Spatial else 5000) + 100 * task + init`이다. 각 호출의 초기 노이즈는 `1000 * episode_seed + zero_based_call_index`로 뽑는다. CPU generator의 float32 노이즈를 사용하고 실제 모델 입력 변환은 각 정책의 기존 경로를 따른다. [시뮬레이터 래퍼](groot/n16/sim_env.py) · [GR00T 정책 변환](groot/n16/execution.py)

π0.5는 공개 아카이브가 참조하는 이전 프로젝트의 `run_rollouts.py`가 빠져 있어, 원본과 같은 seed·init·horizon·action chunk 규칙을 사용하는 **검증된 로컬 simulator 대체 경로**로 실행한다. 기존 파일럿의 Spatial 0/init 0에서 원본과 성공 여부, 환경 스텝 82, 정책 호출 9회가 일치했다. [π0.5 파일럿 실행 기록](cosine-pilot/pi05-libero/metadata.json)

### RoboCasa Kitchen 24

`robocasa24.json`의 **PandaOmron Kitchen 24개 태스크 전부**를 아래 순서와 horizon으로 사용한다. 순서는 GR00T의 모델 노이즈 시드에 들어가므로 유지한다. 프로파일링 seed **100, 101**과 최종 평가 seed **0–9**를 동일하게 두 모델에 적용한다. 기존 한-task 파일럿 및 기존 M40의 reset 관측은 이 프로파일에 합치지 않는다. [24개 태스크 정의](robocasa24.json)

| 태스크 | 최대 스텝 | 태스크 | 최대 스텝 |
| --- | ---: | --- | ---: |
| PnPCounterToCab | 500 | OpenDrawer | 500 |
| PnPCabToCounter | 500 | CloseDrawer | 500 |
| PnPCounterToSink | 700 | TurnOnStove | 500 |
| PnPSinkToCounter | 500 | TurnOffStove | 500 |
| PnPCounterToMicrowave | 600 | TurnOnSinkFaucet | 500 |
| PnPMicrowaveToCounter | 500 | TurnOffSinkFaucet | 500 |
| PnPCounterToStove | 500 | TurnSinkSpout | 500 |
| PnPStoveToCounter | 500 | CoffeeSetupMug | 600 |
| OpenSingleDoor | 500 | CoffeeServeMug | 600 |
| CloseSingleDoor | 500 | CoffeePressButton | 300 |
| OpenDoubleDoor | 1000 | TurnOnMicrowave | 500 |
| CloseDoubleDoor | 700 | TurnOffMicrowave | 500 |

이 표는 **왼쪽 열 위→아래, 오른쪽 열 위→아래** 순서다. GR00T는 기존 PandaOmron 입력·액션 계약으로 **8 actions/query**를 사용하고, 모델 노이즈 시드는 `100000 * env_seed + 1000 * zero_based_task_index + zero_based_call_index`다. Xiaomi는 자체 카메라·proprio·action decoder로 **10 actions/query**를 사용하고 기존 정책의 요청 노이즈 seed **42**를 유지한다. 두 모델의 RoboCasa 소스와 정책 전후처리는 각각 고정한다. [GR00T Kitchen 실행기](groot16-robocasa/run.py) · [Xiaomi Kitchen 실행기](xiaomi/run_sim.py)

## 3. 코사인 프로파일과 맵 생성 규칙

1. 모든 프로파일 에피소드는 **기본 full denoising, dense, batch 1**로 시작한다. 성공한 에피소드와 실패한 에피소드에서 얻은 유효 호출을 모두 포함한다. 예외·OOM·시뮬레이터 장애로 중단된 에피소드는 실행 오류로 분리해 같은 키를 재시도한다.
2. 한 호출의 각 `(layer, attn|mlp)`에서 **실제로 캐시할 출력 텐서**를 전 스텝에 걸쳐 수집한다. 개별 분기의 출력을 펼친 후 FP32로 L2 정규화하고, 모든 `0 ≤ j < k < N`에서 `cos(output[j], output[k])`를 계산한다. π0.5는 action expert attention `o_proj` 출력과 expert MLP 출력, GR00T는 `attn1`과 `ff`, Xiaomi는 `layer.attn`과 `layer.mlp`의 분기 출력을 사용한다. 캐시 지점은 residual 합산 전이다. 1호출당 행 수는 **π0.5 1,620 / GR00T 384 / Xiaomi 720**이다. [검증된 branch profiler](cosine_pilot.py)
3. 각 `(layer, branch, j, k)`에서 호출별 코사인의 **가중 경험적 P10**을 구한다. 에피소드에 동일 가중치를 주고 그 에피소드 안의 호출들에 균등 배분한다. 즉 E개의 프로파일 에피소드 중 호출이 C개인 에피소드의 호출 하나는 `1/(E*C)`를 받는다. 유사도 오름차순 누적 가중치가 0.10 이상인 첫 값을 P10으로 사용한다. 이 선택으로 오래 걸린 태스크가 호출 수만으로 점수를 지배하는 일을 줄인다. 보정 중 norm 0으로 코사인이 정의되지 않은 비교 쌍은 재사용 후보에서 제외한다.
4. Th를 하나 고정하고 각 층·분기를 독립적으로 순회한다. `step 0 = compute`, `last = 0`이다. `k = 1…N−1`에서 `P10(layer, branch, last, k) ≥ Th`이면 `reuse`로 기록하고 `last`를 유지한다. 그 외에는 `compute`로 기록하고 `last = k`로 갱신한다. 마지막 스텝에도 같은 규칙을 적용하며 연속 재사용 길이는 별도로 제한하지 않는다. 예를 들어 step 3을 계산하고 step 4를 생략했다면 step 5는 **step 3과** 비교한다.
5. 생성 완료 후 각 Th의 JSON을 고정하고 SHA-256을 평가 레코드마다 기록한다. 추론은 분기별 마지막 계산값을 재사용하며 캐시는 정책 호출마다 초기화한다. 추론 중 코사인, P10, 임계값 비교는 계산하지 않는다. 원래 timestep, Euler 업데이트, 분기 뒤 gate·residual, action decoder와 환경 제어는 유지한다. 후보 맵의 **재사용 칸 비율**은 계산량과 분리해 보고한다.

## 4. 서버·가중치·실행 환경

이 문서의 러너는 이미 파일럿으로 확인된 3FLOOR 평가 작업공간을 사용한다. GitHub의 tarball은 π0.5 원본과 로그를 제공한다. GR00T·Xiaomi 포팅, 외부 모델 파일, MuJoCo 에셋과 환경은 별도로 준비한다.

| 모델 | 체크포인트 식별자 | 가중치/소스 로컬 경로 (`$TH_PROJECT` 상대) |
| --- | --- | --- |
| π0.5 | `lerobot/pi05_libero_finetuned@7152f13e34c6c115d808aea0e5d08aca74eac14b` | `cosine-pilot/pi05-libero/runtime/checkpoint` |
| GR00T LIBERO | `0xAnkitSingh/GR00T-N1.6-LIBERO@d690a226ad06e81736786f56cf879d2ed1dd3f0f` | `groot/n16/checkpoints/libero` |
| GR00T RoboCasa | `nvidia/GR00T-N1.6-3B@d0814e7ecb19202e7c8468b46098b0b7ef3a6d61` | `groot16-robocasa/checkpoints/GR00T-N1.6-3B` |
| Xiaomi RoboCasa | `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa@82b7c2210c1a39fca4a87e681cffbbed134ccde0` | `xiaomi/ckpt` |

- 원본 3FLOOR 커밋 `a7c4c4a1ca42c7b293cebc50acc07dbcefba9186`. π0.5는 LeRobot `cbc8bfb2e618a16b7d1cb46bdc0f8ac6073c1b29`와 transformers 포크 `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`를 사용한다. π0.5 가중치 SHA-256은 `877b3ec1130548b69af7f8aeef3ec9d3fc7738040f0b9beb490857ec970997ae`다. PaliGemma 토크나이저는 현재 서버 파일럿에서 원본 3개 예시의 token IDs와 mask 일치를 확인한 로컬 파일을 쓴다. [π0.5 로더](cosine-pilot/pi05-libero/run.py)
- GR00T 정책 소스는 `groot/n16/upstream`의 `ead52833afbbf4243f8cd5e7664f48a94de03b19`와 **현재의 paired Gaussian seed 지원 로컬 변경**을 함께 보존한다. Kitchen 시뮬레이터는 `groot16-robocasa/upstream` 커밋 `9b37aa1ce69c73c6d165233fa88128283bba4508`의 RoboCasa submodule `d89d481ce9c76da7f179466981676e268aa842e5`를 쓴다. GR00T LIBERO의 고정 리비전과 SHA는 `groot/n16/protocol.json`에 있다. [GR00T LIBERO 검증값](groot/n16/protocol.json) · [GR00T Kitchen 검증값](groot16-robocasa/checkpoint-verification.json)
- Xiaomi 정책·평가 소스는 `0dd7aef8dc87296246aae812a1f59ccb708e5546`, Xiaomi RoboCasa는 `756598a5be52e052339bb2d957426e39015c2afb`, robosuite는 `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`다. [Xiaomi 체크포인트 검증값](xiaomi/checkpoint-verification.txt)

### 현재 서버 설정

```bash
export TH_PROJECT=/data1/myeonghyeon_cho/3floor-eval
export TH_OUT="$TH_PROJECT/th-cosine-native-results"
export TH_DOC="$TH_PROJECT/th_cosine_reuse_experiment.ko.md"
mkdir -p "$TH_OUT"
# 이 명령은 이 Markdown의 부록 코드 블록만 Python 파일로 추출한다.
awk '/^<!-- TH_RUNNER_BEGIN -->$/{getline;emit=1;next} /^\x60\x60\x60$/{if(emit)exit} emit'   "$TH_DOC" > "$TH_OUT/runner.py"
test -s "$TH_OUT/runner.py"
source "$TH_PROJECT/groot/n16/environment.sh"
export TH_PY="$GROOT_PYTHON"
pi_dir="$TH_PROJECT/cosine-pilot/pi05-libero"
export TH_GR_PYTHONPATH="$PYTHONPATH"
export TH_PI_PYTHONPATH="$pi_dir/runtime/lerobot/src:$pi_dir/runtime/transformers/src:$pi_dir/runtime/python:$TH_PROJECT/source/3FLOOR/thor:$TH_GR_PYTHONPATH"
export TH_PI_HF="$pi_dir/runtime/hf"
export TH_PI_TMP="$pi_dir/runtime/tmp"
"$TH_PY" "$TH_OUT/runner.py" plan > "$TH_OUT/plan.json"
```

`environment.sh`이 셸 변수 `ROOT`를 지정하므로 프로젝트 경로로는 `TH_PROJECT`를 사용한다. `SIM_PYTHON`과 LIBERO 에셋은 이전 파일럿과 같은 경로다. Pi 서브프로세스에서만 Pi용 PYTHONPATH를 사용한다. GR00T는 별도 transformers 4.51.3 overlay를 사용한다.

### H100 이전과 설정

현재 서버와 H100 양쪽에 큰 가중치·에셋을 저장할 디스크 경로를 설정한다. 현재 서버의 체크포인트는 `/data1` 아래에 둔다. H100에서도 `/data1`을 쓸 수 있으면 사용하고, 다른 이름의 대용량 마운트라면 그 경로를 `TH_PROJECT`와 `TH_OUT`에 넣는다. 실제 SSH 호스트와 H100 디스크 경로는 실행할 때 지정한다.

1. H100의 **새 작업공간**으로 아래 경로를 상대 구조 그대로 복사한다. 소스 체크아웃만 다시 하면 GR00T 시드 재현 수정과 simulator overlay가 빠진다. 기존 실험 `results/`, Xiaomi `runs/`, 이전 재사용 맵을 이번 출력 디렉터리로 복사할 필요는 없다.

   | 복사 대상 | 포함할 파일과 의존성 |
   | --- | --- |
   | 공통 | 이 MD, `cosine_pilot.py`, `robocasa24.json` |
   | GR00T 정책 | `groot/n16/upstream/`, `groot/n16/cache/overlay/`, `groot/n16/calibrate.py`, `groot/n16/reuse.py`, `groot/n16/execution.py` |
   | GR00T Kitchen | `groot16-robocasa/run.py`, `sim_worker.py`, `checkpoints/`, `checkpoint-verification.json`, `upstream/`, `cache/sim-overlay/` |
   | Xiaomi Kitchen | `xiaomi/run_server.py`, `run_sim.py`, `action_reuse.py`, `smoke_sim.py`, `ckpt/`, `checkpoint-verification.txt`, `upstream/`, `sim-source/`, `sim-overlay/`, `robosuite-src/` |

   `xiaomi/sim-source/robocasa/models/assets/`와 `groot16-robocasa/upstream/external_dependencies/robocasa/robocasa/models/assets/`에는 다른 디렉터리를 가리키는 절대 링크가 있다. 대상 H100에 원래 경로가 없으면 **두 assets 서브트리만** `rsync -aL SOURCE/ DEST/`로 실파일화해 복사한다. 나머지 소스는 `rsync -aH`로 복사한다. 아래는 현재 서버에서 실행하는 예시이며 SSH 대상은 실제 값으로 넣는다.

   ```bash
   : "${H100_SSH:?사용할 SSH 서버 지정}"
   : "${H100_PROJECT:?H100의 절대 작업 경로 지정}"
   ssh "$H100_SSH" "mkdir -p '$H100_PROJECT'"
   cd "$TH_PROJECT"
   rsync -aHR --exclude='*.pyc'      th_cosine_reuse_experiment.ko.md cosine_pilot.py robocasa24.json      groot/n16/upstream groot/n16/cache/overlay      groot/n16/calibrate.py groot/n16/reuse.py groot/n16/execution.py      groot16-robocasa/run.py groot16-robocasa/sim_worker.py      groot16-robocasa/checkpoints groot16-robocasa/checkpoint-verification.json      groot16-robocasa/cache/sim-overlay      --exclude='/groot16-robocasa/upstream/external_dependencies/robocasa/robocasa/models/assets/***'      --exclude='/xiaomi/sim-source/robocasa/models/assets/***'      groot16-robocasa/upstream      xiaomi/run_server.py xiaomi/run_sim.py xiaomi/action_reuse.py xiaomi/smoke_sim.py      xiaomi/ckpt xiaomi/checkpoint-verification.txt xiaomi/upstream xiaomi/sim-source      xiaomi/sim-overlay xiaomi/robosuite-src "$H100_SSH:$H100_PROJECT/"
   for assets in xiaomi/sim-source/robocasa/models/assets      groot16-robocasa/upstream/external_dependencies/robocasa/robocasa/models/assets; do
     ssh "$H100_SSH" "mkdir -p '$H100_PROJECT/$assets'"
     rsync -aL "$assets/" "$H100_SSH:$H100_PROJECT/$assets/"
   done
   ```

2. H100에서 Python 실행기를 모델별로 준비한다. 기존 표준 환경을 보존하면 **GR00T 정책 Python은 3.12, Torch 2.9.0+cu128, active transformers 4.51.3 overlay**, **Xiaomi 정책 Python은 3.12, Torch 2.8.0+cu128, transformers 4.57.1**, **두 모델의 simulator Python은 기존 Python 3.10 Conda 환경과 sim overlay**다. 양쪽 정책의 FlashAttention 2.8.3은 할당된 H100에서 CUDA BF16 실행이 가능해야 한다. 원본 Python 위치와 실행 플래그는 [GR00T 환경](groot/n16/environment.sh), [GR00T 시뮬레이터 환경](groot16-robocasa/sim_env.sh), [Xiaomi 환경](xiaomi/env.sh)에 기록되어 있다. 이 파일의 하드코딩된 현재 서버의 인터프리터를 H100에서 그대로 가정하지 않는다.

   - 기존 Xiaomi 정책·RoboCasa simulator Conda 환경은 호환되는 H100 호스트로 `conda-pack -p <기존 prefix>`로 패키징해 풀고 `conda-unpack`을 실행하거나 동일 잠금으로 재구축한다. 캐시·overlay·에셋은 Python 환경과 별도로 복사한다.
   - GR00T 정책 환경은 venv다. 현재 서버에서 `uv pip freeze --python /data/calvin/wam_denoising_sweeps/envs/groot-n17-py312/bin/python`로 버전을 확인하고 Python 3.12 ABI를 맞춰 재구축한다. 편집 설치나 머신 로컬 휠은 이전한 경로를 참조하도록 바꾼다. Torch CUDA wheel과 FlashAttention wheel/build의 ABI 및 H100 지원을 확인한다. `groot/n16/cache/overlay`의 바이너리 패키지를 유지하거나 같은 버전으로 재설치한다.

3. H100에서 경로를 지정하고 preload 전 실제 GPU를 확인한다. **두 RoboCasa 런은 같은 H100 한 장에서 순서대로** 실행하는 구성을 기본으로 한다. GPU를 따로 배정한다면 모델별로 dense와 모든 Th가 동일 GPU UUID에 남도록 배정한다. headless 할당에서도 실제 EGL로 카메라 렌더링이 되는지 사전 확인한다.

   ```bash
   export TH_PROJECT=/data1/3floor-eval
   export TH_OUT="$TH_PROJECT/th-cosine-native-results"
   export TH_DOC="$TH_PROJECT/th_cosine_reuse_experiment.ko.md"
   : "${TH_GR_PY:?준비한 GR00T 환경의 Python 절대경로}"
   : "${TH_XR_PY:?준비한 Xiaomi 정책 환경의 Python 절대경로}"
   : "${TH_ROBO_PY:?준비한 RoboCasa simulator 환경의 Python 절대경로}"
   export TH_GR_PY TH_XR_PY TH_ROBO_PY
   export TH_GR_PYTHONPATH="$TH_PROJECT/groot/n16/cache/overlay:$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16"
   export HF_HOME="$TH_PROJECT/cache/hf" XDG_CACHE_HOME="$TH_PROJECT/cache/xdg"
   export TORCH_HOME="$TH_PROJECT/cache/torch" NUMBA_CACHE_DIR="$TH_PROJECT/cache/numba"
   export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
   export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
   export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
   mkdir -p "$TH_OUT" "$HF_HOME"
   awk '/^<!-- TH_RUNNER_BEGIN -->$/{getline;emit=1;next} /^\x60\x60\x60$/{if(emit)exit} emit'      "$TH_DOC" > "$TH_OUT/runner.py"
   test -s "$TH_OUT/runner.py"
   nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv
   nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
   for py in "$TH_GR_PY" "$TH_XR_PY"; do
     "$py" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability()); assert torch.cuda.is_bf16_supported()'
   done
   PYTHONPATH="$TH_PROJECT/xiaomi/sim-overlay:$TH_PROJECT/xiaomi/sim-source:$TH_PROJECT/xiaomi/robosuite-src"      LD_LIBRARY_PATH="$(dirname "$TH_ROBO_PY")/../lib:${LD_LIBRARY_PATH:-}"      "$TH_ROBO_PY" "$TH_PROJECT/xiaomi/smoke_sim.py"
   "$TH_GR_PY" "$TH_OUT/runner.py" plan > "$TH_OUT/plan.json"
   ```

   셸의 `CUDA_VISIBLE_DEVICES`와 EGL device가 할당된 실제 GPU를 가리키도록 맞춘다. NVIDIA 드라이버와 CUDA, GPU UUID, 두 모델의 버전, checkpoint SHA 검증 결과를 `$TH_OUT`에 남긴다. RAM·디스크·EGL·FlashAttention 오류는 실행 장애로 해결한 후 같은 에피소드 키로 재시도한다.

## 5. 실행 순서

앞 절에서 설정한 해당 서버의 셸에서 실행한다. **두 서버에서 프로파일링과 맵 생성 → 4개 조합의 맵 14개 확인 → 두 서버에서 최종 평가와 집계** 순서다. 이미 성공 또는 실패로 끝난 에피소드를 재실행할 때는 별도 결과 디렉터리를 사용한다. 동일 출력 경로에서 중단 후 다시 실행하면 유효한 완료 레코드를 건너뛴다.

새 환경에서 먼저 작은 폐루프 확인을 할 경우 **별도 --out 디렉터리에서** profile … --limit 1을 실행한다. 그 결과는 본 실험 manifest에 합치지 않는다. fit에는 지정된 프로파일 에피소드 전부가 필요하다.

### 5.1 현재 서버에서 프로파일링과 맵 생성

```bash
set -euo pipefail
use_local_pair() {
  if [ "$1" = pi-libero ]; then
    export PYTHONPATH="$TH_PI_PYTHONPATH" HF_HOME="$TH_PI_HF" TMPDIR="$TH_PI_TMP"
  else
    export PYTHONPATH="$TH_GR_PYTHONPATH" HF_HOME="$TH_PROJECT/groot/n16/cache/huggingface"
    unset TMPDIR
  fi
}
for pair in pi-libero gr00t-libero; do
  use_local_pair "$pair"
  "$TH_PY" -u "$TH_OUT/runner.py" profile --pair "$pair" --out "$TH_OUT"
  "$TH_PY" -u "$TH_OUT/runner.py" fit --pair "$pair" --out "$TH_OUT"
done
```

### 5.2 H100에서 프로파일링과 맵 생성

```bash
set -euo pipefail
use_h100_pair() {
  if [ "$1" = gr00t-robocasa ]; then
    export PYTHONPATH="$TH_GR_PYTHONPATH"
    pair_python="$TH_GR_PY"
  else
    unset PYTHONPATH
    pair_python="$TH_XR_PY"
  fi
}
for pair in gr00t-robocasa xiaomi-robocasa; do
  use_h100_pair "$pair"
  "$pair_python" -u "$TH_OUT/runner.py" profile --pair "$pair" --out "$TH_OUT"
  "$pair_python" -u "$TH_OUT/runner.py" fit --pair "$pair" --out "$TH_OUT"
done
```

### 5.3 두 서버의 준비 결과 확인

현재 서버의 pi-libero와 gr00t-libero에서 **26개 프로파일 완료 레코드와 각 3개 맵**, H100의 gr00t-robocasa와 xiaomi-robocasa에서 **48개 프로파일 완료 레코드와 각각 3개·5개 맵**이 있어야 한다. 생성 파일마다 map filename의 Th, plan.json의 Th, JSON의 threshold가 일치해야 한다. 아래 명령을 각 서버에서 실행하고 해당 서버의 두 조합을 확인한 뒤 최종 평가를 시작한다.

```bash
find "$TH_OUT" -path '*/profile/*/episode.json' -type f | sort
find "$TH_OUT" -path '*/maps/th*.json' -type f | sort
```

### 5.4 현재 서버의 최종 평가

5.1과 같은 환경 및 use_local_pair 함수를 사용한다.

```bash
for pair in pi-libero gr00t-libero; do
  use_local_pair "$pair"
  for cond in dense th0.98 th0.96 th0.94; do
    "$TH_PY" -u "$TH_OUT/runner.py" eval --pair "$pair" --out "$TH_OUT" --condition "$cond"
  done
  "$TH_PY" -u "$TH_OUT/runner.py" report --pair "$pair" --out "$TH_OUT"
done
```

### 5.5 H100의 최종 평가

5.2와 같은 환경 및 use_h100_pair 함수를 사용한다.

```bash
use_h100_pair gr00t-robocasa
for cond in dense th0.98 th0.96 th0.94; do
  "$pair_python" -u "$TH_OUT/runner.py" eval --pair gr00t-robocasa --out "$TH_OUT" --condition "$cond"
done
"$pair_python" -u "$TH_OUT/runner.py" report --pair gr00t-robocasa --out "$TH_OUT"

use_h100_pair xiaomi-robocasa
for cond in dense th0.96 th0.94 th0.92 th0.90 th0.88; do
  "$pair_python" -u "$TH_OUT/runner.py" eval --pair xiaomi-robocasa --out "$TH_OUT" --condition "$cond"
done
"$pair_python" -u "$TH_OUT/runner.py" report --pair xiaomi-robocasa --out "$TH_OUT"
```

셸을 닫아도 프로세스를 유지해야 하면 각 호스트의 설정과 실행 명령을 파일에 담아 tmux나 작업 스케줄러에서 로그를 남겨 실행한다.

## 6. 평가 지표·재현 검증·산출물

- **태스크 성공률**. 매 조건에서 task당 같은 10개 초기 상태 또는 seed를 사용한다. 성공·실패를 모두 분모에 포함한다. 환경 horizon 종료는 실패다. 기술 오류나 누락을 0/1로 채우지 않는다. baseline이 성공한 에피소드가 실패로 바뀐 건수와 반대 방향 건수를 짝지어 함께 보고한다.
- **E2E 정책 추론 중앙값과 p90**. batch 1로 시뮬레이터의 한 관측에 대한 정책 호출 시점을 재고, GPU 작업 완료 및 CPU 액션 반환까지 측정한다. 환경의 관측 수집·렌더링, `env.step`, 모델 로딩, 프로파일러 계산과 CSV 기록은 지연시간에서 제외한다. Pi/GR00T LIBERO는 정책용 관측 변환·액션 디코딩을 포함한다. GR00T Kitchen은 `nested(obs,policy)`부터 정책 액션 반환·GPU 동기화까지 포함한다. Xiaomi는 렌더링·crop 후 공식 `EvalClient` 진입부터 액션 반환까지이며 CPU processor, private Pipe 왕복, GPU forward·전송과 action decoder를 포함한다. 각 조건 프로세스의 처음 3개 호출은 성공률에는 반영하고 시간 집계에서만 제외한다. 재시작했다면 그 세션의 처음 3개 호출에도 같은 규칙을 적용한다.
- **비교 기준**. 각 모델·벤치마크 내부의 같은 서버·GPU UUID·런타임에서 dense 대비 `dense median / map median` 배속을 계산한다. 환경 궤적이 달라지면 평가 중 관측도 달라질 수 있다. 지도 자체의 순수 고정입력 비교가 필요할 때는 평가의 동일 초기 관측을 저장해 별도의 같은 입력 replay 지표로 표시한다. H100과 5090의 절대 지연 차이는 이 실험에서 모델 자체의 차이로 해석하지 않는다.
- **동작 검증**. profile에서 모든 policy call × layer × branch × step-pair 조합이 있는지 확인한다. 각 eval은 맵 SHA를 보존한다. π0.5는 첫 obs와 같은 노이즈로 stock dense와 empty-map wrapper가 bitwise 동일한지 확인하고, 통과하면 해당 맵을 적용한다. GR00T는 호출당 실제 재사용 횟수가 맵의 셀 수와 같은지 확인한다. 첫 스텝은 모든 분기에서 계산한다. 어느 모델에서도 기존 denoising 스텝 수와 액션 주기를 줄이지 않는다.
- **짝 비교 검증**. 동일 조건 키의 로봇 상태 해시와 지시문이 일치해야 한다. LIBERO는 초기 proprio 상태를, Kitchen은 reset 직후 물리 시뮬레이터 상태를 해시한다. RGB를 포함한 초기 관측 해시 차이는 별도 집계한다. 작은 렌더링 차이와 실제 초기 상태 변경을 구분한다.
- **보고 단위**. `summary.csv`에 조건별 130 또는 240개 에피소드의 성공 횟수·성공률, 짝 비교, 정책 지연시간 중앙값·p90·배속, 측정 호출 수와 재사용 셀 수를 담는다. `by_task.csv`에서 task당 10회의 성공·지연시간을 확인한다. Th 전체를 보고하고, 최종 평가 데이터를 보고 고른 하나를 그 데이터에서 독립적으로 입증됐다고 해석하지 않는다.

```text
th-cosine-native-results/
  runner.py
  plan.json
  <pair>/
    profile/<episode_id>/{samples.csv,episode.json}
    maps/th0.xx.json
    eval/{dense,th0.xx}/<episode_id>.json
    summary.csv
    by_task.csv
```

문서에서 러너가 추출되는지, 4개 조합의 manifest 개수와 분할이 맞는지, 표본 데이터를 넣었을 때 빈 맵과 연속 재사용 맵 및 결과표가 생성되는지 확인했다. 현재 서버에서 4개 모델·벤치마크 어댑터의 로딩 경로도 점검했다. 전체 프로파일링과 최종 반복 평가는 시작하지 않았다. H100 배포와 실제 결과는 위 체크를 거쳐 별도로 기록한다.

## 부록 · 실행 코드

아래 블록을 4절의 명령으로 추출한다. 프로파일러, 정책 어댑터, 모델 가중치와 시뮬레이터는 위에 명시한 프로젝트 경로를 사용한다.

<details>
<summary>runner.py 소스 펼치기</summary>

<!-- TH_RUNNER_BEGIN -->
```python
from argparse import ArgumentParser
from contextlib import ExitStack, nullcontext
import csv
import hashlib
import importlib.util
from itertools import combinations, product
import json
import math
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from threading import Lock
from unittest.mock import patch

import numpy as np

E = Path(os.environ["TH_PROJECT"]).resolve()
G = E / "groot/n16"
R = E / "groot16-robocasa"
X = E / "xiaomi"
P = E / "cosine-pilot/pi05-libero"
sys.path.insert(0, str(E))

TH_G = ("0.98", "0.96", "0.94")
TH_X = ("0.96", "0.94", "0.92", "0.90", "0.88")
SPECS = {
    "pi-libero": (10, 18, TH_G),
    "gr00t-libero": (4, 32, TH_G),
    "gr00t-robocasa": (4, 32, TH_G),
    "xiaomi-robocasa": (5, 36, TH_X),
}
LIB = {"libero_spatial": (range(10), 1000, 280),
       "libero_10": ((0, 8, 9), 5000, 520)}
KITCHEN = json.loads((E/"robocasa24.json").read_text())["task_horizons_Xiaomi"]
BRANCHES = ("attn", "mlp")


def jobs(pair, profile):
    if pair.endswith("-libero"):
        for suite, (tasks, base, cap) in LIB.items():
            for task, init in product(tasks, (20, 21) if profile else range(10)):
                yield dict(id=f"{suite}_t{task:02d}_i{init:02d}", suite=suite,
                           task=task, init=init, seed=base+100*task+init, cap=cap)
    else:
        for task, cap in KITCHEN.items():
            for seed in ((100, 101) if profile else range(10)):
                yield dict(id=f"{task}_s{seed:03d}", task=task, seed=seed, cap=cap)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fit(pair, work):
    n, layers, thresholds = SPECS[pair]
    keys = [(layer, b, j, k)
            for layer, b in product(range(layers), BRANCHES)
            for j, k in combinations(range(n), 2)]
    columns = {key: col for col, key in enumerate(keys)}
    per_episode, weights, sources = [], [], []
    planned = list(jobs(pair, True))
    for job in planned:
        base = work/"profile"/job["id"]
        rec = read(base/"episode.json")
        if rec["job"] != job or rec["condition"] != "dense-profile" or rec["steps"] != n:
            raise ValueError(f"Wrong profile metadata at {base}")
        calls = rec["calls"]
        values = np.full((calls, len(keys)), np.nan, dtype=np.float32)
        seen = np.zeros_like(values, dtype=bool)
        with (base/"samples.csv").open() as f:
            for r in csv.DictReader(f):
                call = int(r["call"])
                key = int(r["layer"]), r["branch"], int(r["ref_step"]), int(r["step"])
                col = columns[key]
                val = float(r["cosine"])
                if not 0 <= call < calls or seen[call, col] or math.isinf(val) or abs(val) > 1:
                    raise ValueError(f"Invalid or duplicate profile sample in {base}: {r}")
                seen[call, col] = True
                values[call, col] = val
        if calls < 1 or not seen.all():
            raise ValueError(f"Incomplete episode {base}")
        per_episode.append(values)
        weights.extend([1/(len(planned)*calls)]*calls)
        sources.append({"episode":job["id"], "calls":calls, "csv_sha256":digest(base/"samples.csv")})
    values = np.concatenate(per_episode)
    weights = np.asarray(weights, dtype=np.float64)
    q10 = {}
    for key, col in columns.items():
        sample = values[:, col]
        if not np.isfinite(sample).all():
            q10[key] = None
            continue
        order = np.argsort(sample, kind="stable")
        index = np.searchsorted(np.cumsum(weights[order]), .10-1e-12, side="left")
        q10[key] = float(sample[order[index]])
    for th in thresholds:
        plan, cells = [], []
        for layer, b in product(range(layers), BRANCHES):
            last = 0
            for k in range(n):
                source = last if k else None
                score = q10[(layer, b, last, k)] if k else None
                reuse = score is not None and score >= float(th)
                if reuse:
                    plan.append([k, layer, b])
                else:
                    last = k
                cells.append(dict(step=k, layer=layer, branch=b, reuse=reuse,
                                  compared_step=source, source_step=last, q10=score))
        save(work/"maps"/f"th{th}.json", dict(
            pair=pair, threshold=th, steps=n, layers=layers, plan=sorted(plan),
            always_compute_steps=[0], max_consecutive_reuse=None,
            rule="weighted empirical P10, equal episode weight, versus last computed step",
            profile_episodes=sources, cells=cells,
        ))
        print(pair, th, len(plan), "/", n*layers*2, flush=True)


def static_map(pair, work, condition):
    if condition == "dense":
        return [], None
    n, layers, thresholds = SPECS[pair]
    path = work/"maps"/f"{condition}.json"
    obj = read(path)
    if (condition not in {f"th{t}" for t in thresholds}
            or (obj["pair"], obj["steps"], obj["layers"]) != (pair, n, layers)):
        raise ValueError(f"Map identity mismatch: {path}")
    plan = [tuple(cell) for cell in obj["plan"]]
    if len(set(plan)) != len(plan) or any(
        not (0 < k < n and 0 <= l < layers and b in BRANCHES) for k,l,b in plan
    ):
        raise ValueError(f"Invalid reuse cell in {path}")
    return plan, digest(path)


def pipe_worker(stack, cmd, env):
    conn, child = Pipe()
    try:
        proc = subprocess.Popen(cmd + [str(child.fileno())], env=env,
                                pass_fds=[child.fileno()])
    finally:
        child.close()

    def close():
        try:
            conn.send(None)
        except (OSError, EOFError):
            pass
        conn.close()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=15)

    stack.callback(close)
    return conn


def recv(conn):
    msg = conn.recv()
    if isinstance(msg, dict) and "error" in msg:
        raise RuntimeError(msg["error"])
    return msg


def xr_worker(fd):
    from transformers import AutoProcessor
    sys.path.insert(0, str(X))
    import run_sim as sim
    proc = AutoProcessor.from_pretrained(str(X/"ckpt"), trust_remote_code=True, use_fast=False)

    class Policy(sim.xr.EvalClient):
        def __call__(self, *args, **kwargs):
            t = time.perf_counter()
            out = super().__call__(*args, **kwargs)
            self.client.last_latency = (time.perf_counter()-t)*1000
            return out

    if dict(sim.xr.TASK_MAX_STEPS) != KITCHEN:
        raise ValueError("Xiaomi task/horizon manifest differs from RoboCasa 24")
    with Connection(fd) as conn:
        policy = Policy.__new__(Policy)
        policy.processor = proc
        policy.client = sim.LocalClient(proc, conn)
        while True:
            job = conn.recv()
            if job is None:
                break
            policy.client.variant = "native5"
            result = sim.episode(job["task"], job["seed"], "native5", policy, X)
            conn.send(("episode", result))


def xr_inference(conn, model, engine, job, plan, measure, n):
    from run_server import to_device
    import torch
    native_cells = {(k, 2*l+int(b == "mlp")) for k,l,b in plan}

    def predict(inputs):
        with engine.activate("reuse", native_cells) if native_cells else nullcontext():
            result = model(**inputs, num_steps=n).actions
            if native_cells and engine.step != n-1:
                raise ValueError("Xiaomi denoising-step count differs")
        return result

    run = measure(predict)
    conn.send(job)
    while True:
        variant, arrays = recv(conn)
        if variant == "episode":
            row = arrays
            return dict(success=bool(row["success"]), steps=row["steps"], calls=row["calls"],
                        latency_ms=row["inference_ms"], initial_state=row["initial_state_sha256"],
                        initial_observation=row["initial_rgb_state_sha256"], instruction=row["instruction"])
        if variant != "native5" or arrays["seed"] != 42:
            raise ValueError("Unexpected Xiaomi policy request")
        inp = to_device(arrays, model)
        out = run(inp).float().cpu().numpy()
        torch.cuda.synchronize()
        conn.send(((out.shape, out.tobytes()), 0.0))


def libero_inference(conn, job, predict, reset, torch):
    reset()
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    conn.send((job["suite"], job["task"], job["init"], job["seed"], False))
    times, first, raw_hash, instruction = [], None, None, None
    while True:
        raw, step, horizon, done, success, _ = recv(conn)
        if horizon != job["cap"]:
            raise ValueError("LIBERO horizon differs from manifest")
        if done:
            break
        if not times:
            state = ("pos", "quat", "gripper")
            first = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in state)).hexdigest()
            raw_hash = hashlib.sha256(b"".join(np.asarray(raw[k]).tobytes() for k in (*state,"image","wrist"))).hexdigest()
            instruction = str(raw["prompt"])
        torch.cuda.synchronize()
        start = time.perf_counter()
        actions = predict(raw, job["seed"]*1000+len(times))
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
        conn.send(actions)
    return dict(success=bool(success), steps=step, calls=len(times), latency_ms=times,
                initial_state=first, initial_observation=raw_hash, instruction=instruction)


def run(pair, work, profile, condition, limit):
    import torch
    from cosine_pilot import BranchCosineRecorder

    n, layers, _ = SPECS[pair]
    plan, map_sha = ([], None) if profile else static_map(pair, work, condition)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    with ExitStack() as stack, torch.inference_mode():
        env = dict(os.environ)
        warmup_calls = 3
        if pair.endswith("-robocasa"):
            sim_lib = Path(env["TH_ROBO_PY"]).parent.parent / "lib"
            env["LD_LIBRARY_PATH"] = f"{sim_lib}:{env.get('LD_LIBRARY_PATH','')}"
        if pair.endswith("-libero"):
            env["PYTHONPATH"] = f"{G}/cache/sim-overlay:{G}"
            conn = pipe_worker(stack, [env["SIM_PYTHON"], str(G/"simulation.py")], env)
        if pair == "pi-libero":
            pi = load_module("pi05_pilot_adapter", P/"run.py")
            torch.set_float32_matmul_precision("highest")
            policy, pre, post, env_pre, env_post, _ = pi.init_policy()
            blocks = policy.model.paligemma_with_expert.gemma_expert.model.layers
            modules = [(i,b,m) for i,block in enumerate(blocks)
                       for b,m in (("attn",block.self_attn.o_proj),("mlp",block.mlp))]
            if not profile:
                import pi05_reuse_map as reuse
                nested = {}
                for k,l,b in plan:
                    nested.setdefault(str(k),{}).setdefault(str(l),[]).append(b)
                map_obj = dict(num_steps=n, map=nested, guards=dict(
                    always_compute_steps=[0], max_consecutive_reuse=None))
                reuse.validate(map_obj)
                reuse.apply_reuse_map(policy, map_obj, compile_mode=None, exact_opts=None)
            checked_pi = False

            def conduct(job, measure):
                predict_chunk = measure(policy.predict_action_chunk)

                def predict(raw, seed):
                    nonlocal checked_pi
                    noise = torch.randn((1,50,32), generator=torch.Generator().manual_seed(seed)).cuda()
                    batch = pi.get_inputs(raw, env_pre, pre)
                    if not profile and not checked_pi:
                        reuse.remove_reuse_map(policy)
                        stock = policy.predict_action_chunk(batch, noise=noise)
                        empty = dict(map_obj, map={})
                        reuse.apply_reuse_map(policy, empty, compile_mode=None, exact_opts=None)
                        dense = policy.predict_action_chunk(batch, noise=noise)
                        if not torch.equal(stock, dense):
                            raise ValueError("pi0.5 empty wrapper differs from stock on paired input")
                        reuse.apply_reuse_map(policy, map_obj, compile_mode=None, exact_opts=None)
                        checked_pi = True
                    chunk = predict_chunk(batch, noise=noise)
                    if chunk.shape != (1,50,7) or not torch.isfinite(chunk).all():
                        raise ValueError("Invalid pi0.5 action chunk")
                    return torch.stack([env_post({"action":post(a)})["action"][0]
                                        for a in chunk[:,:10].transpose(0,1)]).cpu().numpy()

                return libero_inference(conn, job, predict, policy.reset, torch)
        elif pair.startswith("gr00t-"):
            from reuse import ReuseController
            if pair.endswith("-libero"):
                from execution import make_policy, obs_for_policy, actions_to_env
                policy, ctrl = make_policy("libero_spatial")

                def conduct(job, measure):
                    forward = measure(policy.get_action)

                    def predict(raw, seed):
                        ctrl.begin(seed)
                        action,_ = forward(obs_for_policy(raw, policy))
                        if ctrl.reused != len(plan):
                            raise ValueError("GR00T reused branch count differs")
                        return actions_to_env(action)

                    return libero_inference(conn, job, predict, policy.reset, torch)
            else:
                sys.path.insert(0, str(G))
                from gr00t.data.embodiment_tags import EmbodimentTag
                from gr00t.policy.gr00t_policy import Gr00tPolicy
                rc = load_module("groot_kitchen_runner", R/"run.py")
                env["PYTHONPATH"] = ":".join(map(str, (
                    R/"cache/sim-overlay", X/"sim-overlay",
                    R/"upstream/external_dependencies/robocasa", X/"robosuite-src")))
                conn = pipe_worker(stack, [env["TH_ROBO_PY"],str(R/"sim_worker.py"),"--fd"], env)
                policy = Gr00tPolicy(EmbodimentTag.ROBOCASA_PANDA_OMRON,str(rc.MODELDIR),device="cuda:0")
                ctrl = ReuseController(policy.model.action_head)

                def conduct(job, measure):
                    forward = measure(policy.get_action)

                    def sync_forward(raw):
                        torch.cuda.synchronize()
                        out = forward(raw)
                        torch.cuda.synchronize()
                        return out

                    cfg = dict(steps=n, plan=plan)
                    with patch.object(policy, "get_action", sync_forward):
                        row = rc.run_episode(conn, policy, ctrl, condition, cfg, job["task"], job["seed"], Lock())
                    return dict(success=row["success"],steps=row["env_steps"],calls=row["calls"],
                                latency_ms=row["query_wall_ms"], initial_state=row["initial_state_sha256"],
                                initial_observation=row["initial_rgb_sha256"],instruction=row["instruction"])
            if ctrl.head.num_inference_timesteps != n:
                raise ValueError("GR00T checkpoint default denoising steps differ")
            ctrl.configure(n, plan)
            modules = [(i,b,m) for i,block in enumerate(ctrl.blocks)
                       for b,m in (("attn",block.attn1),("mlp",block.ff))]
        else:
            sys.path.insert(0, str(X))
            from run_server import load_model
            from action_reuse import ActionReuse
            torch.set_float32_matmul_precision("highest")
            model = load_model()
            engine = ActionReuse(model)
            modules = [(i,b,getattr(layer,b)) for i,layer in enumerate(model.dit.layers) for b in BRANCHES]
            env["PYTHONPATH"] = ":".join(map(str,(X/"sim-overlay",X/"sim-source",X/"robosuite-src")))
            conn = pipe_worker(stack, [env["TH_ROBO_PY"], __file__, "xr-worker"], env)

            def conduct(job, measure):
                return xr_inference(conn, model, engine, job, plan, measure, n)

        if len(modules) != layers*2:
            raise ValueError("Unexpected number of action-expert layers")
        remaining_warmup = warmup_calls
        for job in list(jobs(pair, profile))[:limit]:
            base = work/"profile"/job["id"] if profile else work/"eval"/condition
            target = base/"episode.json" if profile else base/f"{job['id']}.json"
            if target.is_file():
                prior = read(target)
                if (prior["job"],prior["condition"],prior["map_sha256"]) != (job,condition,map_sha):
                    raise ValueError(f"Resume mismatch: {target}")
                if profile and not (base/"samples.csv").is_file():
                    raise ValueError(f"Missing completed profile CSV: {base}")
                continue
            context = BranchCosineRecorder(modules,n,base/"samples.csv") if profile else nullcontext()
            with context as recorder:
                row = conduct(job, recorder.wrap if profile else lambda fn:fn)
            times = row.pop("latency_ms")
            if (len(times) != row["calls"] or row["calls"] < 1 or not 0 < row["steps"] <= job["cap"]
                    or any(not math.isfinite(t) or t <= 0 for t in times)):
                raise ValueError(f"Invalid rollout result: {job['id']}")
            if profile and recorder.calls != row["calls"]:
                raise ValueError("Profile observations do not match episode")
            discard = min(remaining_warmup,len(times))
            remaining_warmup -= discard
            row.update(job=job, condition=condition, steps_native=n, steps_env=row["steps"],
                       map_sha256=map_sha, gpu=torch.cuda.get_device_name(),
                       gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                       hostname=platform.node(),
                       torch_version=torch.__version__, cuda_version=torch.version.cuda,
                       latency_ms=[] if profile else times,
                       latency_include_from=None if profile else discard)
            row["steps"] = n
            save(target,row)
            print(pair, condition, job["id"], row["success"], row["calls"], flush=True)


def report(pair, work):
    _,_,thresholds = SPECS[pair]
    planned = list(jobs(pair,False))
    baseline = None
    summary, by_task = [], []

    def runtime(row):
        return tuple(row[k] for k in ("hostname","gpu","gpu_uuid","torch_version","cuda_version"))
    for condition in ("dense", *[f"th{t}" for t in thresholds]):
        plan, map_sha = static_map(pair,work,condition)
        rows = [read(work/"eval"/condition/f"{job['id']}.json") for job in planned]
        for job,row in zip(planned,rows,strict=True):
            if (row["job"]!=job or row["condition"]!=condition or row["map_sha256"]!=map_sha):
                raise ValueError("Episode or map mismatch")
        devices = {runtime(row) for row in rows}
        if len(devices)!=1:
            raise ValueError("Mixed runtime/device in condition")
        if condition=="dense":
            baseline = rows
        if devices != {runtime(baseline[0])}:
            raise ValueError("Baseline and map were run under different runtimes/devices")
        if any((a["initial_state"],a["instruction"])!=(b["initial_state"],b["instruction"])
               for a,b in zip(baseline,rows,strict=True)):
            raise ValueError("Baseline and mapped rollout initial states/instructions differ")
        values = [t for row in rows for t in row["latency_ms"][row["latency_include_from"]:]]
        misses = sum(a["initial_observation"] != b["initial_observation"]
                     for a,b in zip(baseline,rows,strict=True))
        med = float(np.median(values))
        summary.append(dict(condition=condition, episodes=len(rows), success=sum(r["success"] for r in rows),
                            success_pct=100*sum(r["success"] for r in rows)/len(rows),
                            gained=sum(not a["success"] and b["success"] for a,b in zip(baseline,rows,strict=True)),
                            lost=sum(a["success"] and not b["success"] for a,b in zip(baseline,rows,strict=True)),
                            initial_observation_hash_mismatches=misses, timed_calls=len(values),
                            median_ms=med, p90_ms=float(np.percentile(values,90)),
                            speedup_vs_dense=summary[0]["median_ms"]/med if summary else 1.0,
                            reuse_cells=len(plan), gpu=rows[0]["gpu"]))
        task_keys = dict.fromkeys((job.get("suite","kitchen24"),job["task"]) for job in planned)
        for suite,task in task_keys:
            subset = [r for r in rows if (r["job"].get("suite","kitchen24"),r["job"]["task"]) == (suite,task)]
            timings = [t for r in subset for t in r["latency_ms"][r["latency_include_from"]:]]
            by_task.append(dict(condition=condition, suite=suite, task=task, episodes=len(subset),
                                success=sum(r["success"] for r in subset), timed_calls=len(timings),
                                median_ms=float(np.median(timings)) if timings else "",
                                p90_ms=float(np.percentile(timings,90)) if timings else ""))
    for name,records in (("summary.csv",summary),("by_task.csv",by_task)):
        with (work/name).open("w",newline="") as f:
            writer = csv.DictWriter(f, list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(summary,indent=2))


def main():
    parser = ArgumentParser()
    parser.add_argument("phase",choices=("plan","profile","fit","eval","report","xr-worker"))
    parser.add_argument("fd",nargs="?",type=int)
    parser.add_argument("--pair",choices=SPECS)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--condition",default="dense")
    parser.add_argument("--limit",type=int)
    a = parser.parse_args()
    if a.phase=="xr-worker":
        xr_worker(a.fd)
        return
    if a.phase=="plan":
        result={p:{"thresholds":SPECS[p][2],
                   "profile":list(jobs(p,True)), "eval":list(jobs(p,False))} for p in SPECS}
        print(json.dumps(result,indent=2))
        return
    if a.pair is None or a.out is None:
        parser.error("--pair and --out are required")
    work=a.out.resolve()/a.pair
    if a.phase=="fit":
        fit(a.pair,work)
    elif a.phase=="report":
        report(a.pair,work)
    else:
        profile=a.phase=="profile"
        condition="dense-profile" if profile else a.condition
        run(a.pair,work,profile,condition,a.limit)


if __name__=="__main__":
    main()
```

</details>
