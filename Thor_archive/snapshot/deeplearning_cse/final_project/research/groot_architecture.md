# GR00T N1.7: 실제 체크포인트와 latency 측정 경계

기준 소스는 NVIDIA 공식 Isaac-GR00T commit `944fe70c4fd54e3fcb80a7d7258a328f9c061176`, 가중치는 `nvidia/GR00T-N1.7-3B` revision `2fc962b973bccdd5d8ce4f67cc63b264d6886495`이다. Cosmos 설정/토크나이저는 인증된 공식 `nvidia/Cosmos-Reason2-2B` revision `9ce19a195e423419c349abfc86fd07178b230561`를 사용한다. 큰 Cosmos 가중치를 별도로 다시 받지 않고, 전체 backbone을 이미 포함한 GR00T 가중치를 모든 tensor 이름과 shape를 검사하여 로드한다.

## README 기본값과 실제 측정 모델을 구별해야 한다

| 항목 | 현 소스 기본값 | 다운로드한 체크포인트 |
|---|---:|---:|
| VLM 유지 decoder block 수 | 12 | **16** |
| action DiT block 수 | 16 | **32** |
| backbone BF16 로드 설정 | false | true |
| denoising 횟수 | 4 | 4 |
| action chunk 길이 | 40 | 40 |
| state/action 최대 차원 | 132/132 | 132/132 |

실제 구성의 근거는 [체크포인트 config](https://huggingface.co/nvidia/GR00T-N1.7-3B/blob/2fc962b973bccdd5d8ce4f67cc63b264d6886495/config.json)이며, [소스 기본값](https://github.com/NVIDIA/Isaac-GR00T/blob/944fe70c4fd54e3fcb80a7d7258a328f9c061176/gr00t/configs/model/gr00t_n1d7.py)만 보고 모델 계산량을 추정하면 안 된다.

CPU 검증에서 1,031개 checkpoint tensor가 빠짐없이 로드되었으며 missing/unexpected/meta tensor는 없다. 저장된 tensor 원소 수는 3,455,180,928개다. 이 중 embedding과 LM head의 동일한 가중치를 검증하여 공식 tied-weight 구조를 복원하면 고유 parameter는 **3,144,016,000개**다. 모두 BF16으로 추론한다. 이는 index metadata의 고유 parameter 수와 일치한다.

## 기본 입력

기본은 사전학습된 G1 embodiment `real_g1_relative_eef_relative_joints`, projector ID 25이다. 카메라는 `ego_view` 하나이며 시간 이력은 두 장(`[-20, 0]`)이다. 입력은 공식 `VLAStepData→processor→collator` 정책 경로를 통과한다. 입력 이미지는 256×256 RGB uint8 합성 영상이며, robot state는 체크포인트 통계의 평균값과 유효한 회전 표현을 사용한다. 합성 입력이므로 작업 성공률을 측정하는 실험은 아니다.

CPU processor 실측 shape:

| 텐서/항목 | B=1 기본값 |
|---|---|
| raw images | 1 camera × 2 history frames × 256×256×3 |
| checkpoint crop 설정 | 230×230 |
| Qwen `image_grid_thw` | `[1,16,16]` × 2 |
| ViT patch token 수 | 512개, 두 이미지 합계 |
| merge 후 이미지 token | 128개 |
| 텍스트·특수토큰 포함 VLM sequence | 148개 |
| `pixel_values` | `[512,1536]` |
| 정규화·padding state | `[1,1,132]` |
| DiT query | state 1 + action 40 = 41 tokens |
| 정규화 모델 출력 | `[1,40,132]` |

crop 크기를 patch 수로 단순 나눠 추정하지 않고 **processor가 실제 생성한 grid**를 기록한다. Qwen processor가 patch/merge 단위에 맞게 다시 resize한다. 카메라 1개·현재 시점 1장 ablation은 sequence 82, 카메라 3개·history 2장 synthetic ablation은 sequence 412다. 카메라 추가는 원래 G1 embodiment 구성을 확장한 합성 실험이라는 표시가 필요하다.

## 계층별 실행

1. **CPU preprocessing**: checkpoint percentile 기반 state 정규화, padding, 평가용 이미지 변환, chat template, Qwen image/text processor.
2. **입력 이동**: floating tensor를 GPU BF16으로, 정수 텐서를 GPU로 옮긴다.
3. **VLM backbone**:
   - vision patch Conv3D, 24개 vision transformer block, spatial merger와 3개 deep-stack merger;
   - language embedding, 16개 retained Qwen decoder block, RMSNorm;
   - vocabulary LM head. 공식 forward가 logits를 만들고 action policy는 hidden state를 읽는다. 이 projection도 실행되므로 프로파일에서 누락하거나 임의로 제거하지 않는다.
4. **action conditioning**: VLM LayerNorm, 4개의 VL self-attention block, G1 projector를 선택하는 state MLP `132→1024→1536`.
5. **flow-matching denoising 4회**:
   - action/time encoder, learned action position embedding;
   - state token과 action tokens 결합;
   - DiT timestep encoder;
   - 32개 DiT block;
   - output normalization/modulation/projection `1536→1024`;
   - embodiment action decoder `1024→1024→132`;
   - Euler action update.
6. **CPU postprocessing**: normalized action GPU→CPU FP32 복사, native joint group 분리, denormalization, relative action의 absolute 표현 복원.

[공식 추론 경로](https://github.com/NVIDIA/Isaac-GR00T/blob/944fe70c4fd54e3fcb80a7d7258a328f9c061176/gr00t/model/gr00t_n1d7/gr00t_n1d7.py), [Qwen backbone](https://github.com/NVIDIA/Isaac-GR00T/blob/944fe70c4fd54e3fcb80a7d7258a328f9c061176/gr00t/model/modules/qwen3_backbone.py), [processor](https://github.com/NVIDIA/Isaac-GR00T/blob/944fe70c4fd54e3fcb80a7d7258a328f9c061176/gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py)를 직접 사용한다.

DiT block은 width 1536, 32 heads, head width 48, FFN inner width 6144다. 한 denoising 단계마다 홀수 index의 16개 block은 self-attention이다. 짝수 index의 16개 block은 text/non-image cross-attention 8개와 image cross-attention 8개로 나뉜다. 따라서 기본 4단계에 **128개 DiT block 호출**이 있다. image/text mask는 attention mask이며 해당 token을 실제로 잘라내는 처리가 아니다. 단계 사이 cross-attention K/V cache도 없다. [공식 DiT 구현](https://github.com/NVIDIA/Isaac-GR00T/blob/944fe70c4fd54e3fcb80a7d7258a328f9c061176/gr00t/model/modules/dit.py)

## 측정 해석과 재현 조건

- uninstrumented end-to-end latency는 preprocessing부터 decoded action 반환까지이며, model load/네트워크 serving/파일 읽기/robot action 실행을 제외한다.
- 상세 module CUDA event 구간은 host launch gap과 hook overhead를 포함하는 stream span이다. GPU busy 시간으로 해석하면 안 된다. GPU kernel time은 별도의 torch.profiler pass에서 얻는다.
- `denoise_step_transformer`는 각 단계의 **DiT forward만** 감싼다. action encoder, decoder, Euler update는 상위 denoising loop에 포함되지만 이 step subspan에는 없다. 그래프 제목에도 이 경계를 표시해야 한다.
- official checkpoint의 FlashAttention 선호 대신 **PyTorch SDPA eager**를 명시적으로 선택한다. 훈련된 parameter와 수학적 모델 구조는 바꾸지 않는다. TensorRT/torch.compile/CUDA graph 최적화 성능으로 일반화하면 안 된다.
- 원래 사용 중인 환경을 수정하지 않고 `environment/groot`에 작은 dependency overlay를 만들었다. Torch 2.10.0+cu130/torchvision 0.25.0+cu130/numpy 1.26.4는 π0.5와 같은 기존 runtime을 재사용하고 transformers 4.57.3, diffusers 0.35.1, albumentations 1.4.18을 별도로 고정한다. Python 3.10이므로 공식 pyproject의 Python 3.12와 다르며 버전을 결과에 기록한다.
- source의 training registry import만 건너뛰고 inference/processor class는 원본을 import한다. 체크포인트 로딩에는 meta construction, 전체 state assignment, tied-weight 일치 확인, 공식 RoPE buffer 복원이 적용된다. random/uninitialized weight로 추론하지 않는다.
- 기본 π0.5와 비교할 때 이미지/이력 수, action horizon, action dimension, NFE가 다르다. 두 native latency를 보여줄 수 있지만 비율을 통제된 architecture speedup으로 표현할 수 없다.
- chunk latency를 40으로 나눈 수치는 로봇 제어 반응 지연이 아니다. 정책 요청 빈도와 chunk 내 action 빈도를 구분한다.

CPU-only 준비 검증 결과는 `groot_cpu_validation.json`에 있다. 이 준비 단계에서는 CUDA initialization과 model forward를 실행하지 않았다. 실제 GPU 실행은 상위 GPU/task 점유 guard가 허용할 때만 `scripts/run_groot.sh`로 수행한다.
