# exp2 0단계 정찰: 재사용할 것, π0.5 코드 구조, FLOPs, 계획 수정점

작성 2026-12-04 03:00 KST. 읽기만 했고, 마지막의 dry-run 1건만 GPU1을 썼습니다(sbkim 작업과 공유, latency 측정 없음).

## 1. 기존 프로젝트에서 재사용하는 것

**기준선 결과** (`results/SUMMARY.md`)
- 조건: LIBERO-Spatial task 0–1 × init 0–9 = 20 ep, eager, GPU1(RTX PRO 5000).
- A–C는 12-04 02:30에 완료했습니다. 측정 당시 GPU1의 다른 사용자 사용률은 7–15%였습니다.

| run | 성공 | expert ms/chunk | A 대비 | chunk 전체 ms |
|---|---|---|---|---|
| A 10 step | 20/20 | 184.4 ± 13.1 | - | 264.1 |
| B8 (step 8) | 20/20 | 148.9 ± 11.9 | −19.2% | 228.4 |
| C9 (attention 9개 레이어 × 홀수 step) | 20/20 | 161.2 ± 5.6 | −12.6% | 240.2 |
| step 4 (12-03 sweep) | 20/20 | 76.2 | (−59% 추정) | 156.4 |

- 변형 8개를 포함해 모든 config가 20/20입니다. Spatial의 성공률은 포화 상태입니다.

**코드**
- `src/run_rollouts.py`: `make_env`(init state 지정), `obs_to_batch`(runner 전처리 경로), 성공 판정 루프. exp2의 수집과 평가 runner가 그대로 import합니다.
- `src/instrument.py`: `GemmaAttention.forward` 단위로 attention branch를 재사용하고 chunk 타이머를 둡니다.
  - exp2는 MLP까지 다뤄야 해서 한 단계 위인 `GemmaDecoderLayer.forward`를 패치하는 `x2core.py`를 새로 만들었습니다.
  - 공유 lerobot 체크아웃은 수정하지 않고, class 단위 runtime patch만 합니다.
- `src/verify_BC.py`: 고정 입력·고정 noise로 결과가 비트 단위로 같은지 확인하는 방식. `x2core.check_exact`가 같은 방식을 씁니다.
- `scripts/wait_idle_gpu.sh`의 유휴 기준(사용률 ≤10%, 여유 메모리 ≥16 GB)을 `gpu_gate.py` 함수 하나로 옮겼습니다.
  - GPU1만 봅니다.
  - 자기 프로세스가 쥔 메모리는 여유로 계산합니다.
  - 유휴가 아니면 5분마다 다시 확인합니다.

## 2. π0.5 코드에서 확인한 것

| 항목 | 값 | 위치 |
|---|---|---|
| action expert | Gemma 300M 변형: 18 layer, hidden 1024, MLP 4096(gate/up/down, gelu_tanh), query head 8, KV head 1(MQA), head_dim 256 | `modeling_pi05.py:343-353` |
| action token | 50 (chunk_size). action 차원은 32로 padding, 실제 7 | config |
| prefix 길이 | 카메라 3 × 256 + 언어 200 = 968 token. 세 번째 카메라는 빈 카메라로 mask=0이지만 eager attention에서는 계산됨 | config `empty_cameras: 1` |
| denoising 루프 | `PI05Pytorch.sample_actions`. `num_steps` 인자(기본 `config.num_inference_steps` = 10), `dt = −1/num_steps`, t = 1.0 → 0.1, `x ← x + dt·v` (t = 1이 noise) | `modeling_pi05.py:819-899` |
| timestep 조건 | `embed_suffix`: sinusoidal(t) → time_mlp_in → silu → time_mlp_out → silu = `adarms_cond`. 샘플당 1개이고 token마다 따로 있지 않음. action token 자체는 `action_in_proj(x_t)`만 | `:716-761` |
| modulation 적용 위치 | `GemmaRMSNorm(cond)`: dense(cond) → scale, shift, gate. 출력 = norm(x)·(1+scale)+shift, gate는 `_gated_residual`(x + y·gate)에 씀. 각 layer에서 input_layernorm → attention → gated residual, post_attention_layernorm → MLP → gated residual. 최종 norm도 adaRMS | transformers `modeling_gemma.py:73-104, 344-383` |
| modulation 후 입력을 잡는 곳 | 패치한 layer forward 안에서 `u_attn = input_layernorm(h, cond)[0]`, `u_mlp = post_attention_layernorm(h', cond)[0]`. 둘 다 그대로 텐서로 받음 | `x2core._layer_forward` |
| prefix KV 공유 | `sample_actions`에서 PaliGemma prefix forward를 `use_cache=True`로 1회 실행. 각 denoise step은 `use_cache=False`로 prefix K/V를 이어 붙임(`torch.cat`). 다시 계산하지 않고 cache도 바뀌지 않음 | `:852-858`, `GemmaAttention.forward` |
| 초기 noise | `sample_noise` = `torch.normal`(device, (B,50,32), fp32). `predict_action_chunk(batch, noise=...)`가 `sample_actions`까지 전달하므로 고정 noise를 주입할 수 있음 | `:657, 836-843, 1312-1321` |
| compile | ckpt 설정은 `compile_model=True`, `torch.compile(sample_actions, mode="max-autotune")` | `:609-613` |

## 3. 모듈별 FLOPs (MAC, 관측 1개, action token 50개 기준)

- expert는 prefix token을 처리하지 않습니다. attention의 key는 prefix 968 + action 50 = 1,018개입니다.
- 계산 결과는 `x2core.flops_model()`과 `results/dryrun_check.json`에 있습니다.

| 모듈 | MAC / layer / step | expert 대비 비중 |
|---|---|---|
| q_proj (1024→2048) | 104.9 M | 9.7% |
| k_proj + v_proj (1024→256 ×2) | 26.2 M | 2.4% |
| **QKV 합계** | 131.1 M | 12.1% |
| **attention core** (QKᵀ, PV; 8 head × 50 × 1018 × 256 × 2) | 208.5 M | 19.3% |
| **o_proj** (2048→1024) | 104.9 M | 9.7% |
| attention branch 합계 | 444.4 M | 41.1% |
| **MLP** (gate, up, down; 1024↔4096) | 629.1 M | 58.2% |
| adaRMS dense × 2 (샘플당) | 6.3 M | 0.6% |
| layer 합계 | 1,079.9 M | |
| step당 (18 layer + in/out proj·time MLP·final norm 8.5 M) | 19.45 G | |
| 10 step | 194.5 G | 100% |

- **step 축소:** step당 비용이 모든 step에서 같으므로 8 / 6 / 4 step은 expert FLOPs를 정확히 20 / 40 / 60% 줄입니다. VLM prefix FLOPs는 expert 계산에 포함하지 않았습니다.
- **재사용 상한:** 공통 가드를 적용하면 상한이 정해집니다. 가드는 다음과 같습니다.
  - step 0과 9는 항상 계산합니다.
  - 같은 칸은 연속으로 최대 2회까지만 재사용합니다.
  - 그러면 한 칸은 10 step 중 최대 6 step({1,2,4,5,7,8})만 재사용할 수 있습니다.
  - 따라서 attention + MLP 전체 재사용은 최대 59.6%이고, attention만 재사용하면 최대 24.7%입니다.
- 참고로 eager 측정에서 attention이 expert 시간에서 차지하는 비중은 약 45%였습니다(12-03 sweep 추정). FLOPs 비중 41%와 비슷합니다. Q1에서 직접 잽니다.

## 4. 계획 수정점

1. **재사용 칸을 (step k, layer l, 모듈 m ∈ {attn branch, MLP})로 정했습니다.**
   - attention core의 입력은 step마다 변하지 않는 prefix KV와 action token의 q/k/v뿐입니다.
   - 그래서 q/k/v를 이전 step 값으로 재사용하면 core와 o_proj 출력도 이전 step과 정확히 같아집니다. 결과는 attention branch 전체 재사용과 같은데 절감은 더 작습니다(12% 대 41%).
   - core나 o_proj만 따로 재사용하는 것도 같은 이유로 의미가 없습니다.
   - Q2 유사도는 QKV / core / o_proj / MLP를 따로 보고합니다. Q3·Q4의 재사용 단위는 attn branch와 MLP입니다.
   - 재사용하는 값은 gated residual 이전의 branch 출력입니다. gate, norm, residual은 그 step의 timestep 조건으로 항상 계산합니다.
2. **가드 때문에 생기는 제약을 미리 적어 둡니다.**
   - 60% 지점은 59.6%이고, 모든 칸을 {1,2,4,5,7,8}에서 재사용하는 map 하나뿐입니다. 이 지점에서는 U와 M이 같습니다.
   - A(attention만 재사용)는 20% 지점까지만 만들 수 있습니다(최대 24.7%).
3. **batch 수치 잡음이 있습니다(dry-run 결과).**
   - 같은 관측을 batch 1과 batch 4로 돌리면 bf16 GEMM 경로가 달라져 action MSE가 1.6–3.8e-5만큼 차이 납니다.
   - 비교해 보면, 18개 layer의 attention을 step 1에서 한 번 재사용한 효과가 MSE 5.2e-6으로 이보다 작습니다.
   - 그래서 모든 비교(기준선 대 정책, 칸 하나 교체 대 기준선)는 같은 batch 구성 안에서만 합니다. 이 잡음 크기는 결과에 기준선으로 함께 적습니다.
4. **A–C 기준선은 이미 있습니다.** 그래서 1단계는 관측 저장만 하면 됩니다.
5. **noise 고정 방식:** 수집 rollout에서 호출 c의 noise는 CPU generator(seed = 에피소드 seed × 1000 + c)로 만듭니다. lerobot 기본 RNG와는 다른 noise입니다. 3단계 폐루프도 같은 방식으로 짝 비교합니다.
6. **관측 수:** Spatial 20 ep(약 200 호출) + libero_10 15 ep(약 400 호출 예상)를 전부 저장합니다. 분석에는 suite별로 140개씩 seed 0 무작위 추출해 280개를 쓰고, 50 / 50으로 나눕니다.
7. **action 오차 정의:** 같은 관측, 같은 noise, 같은 batch에서 10-step 원본 대비 MSE입니다. 정규화된 action 공간, chunk 50 × 7차원 기준입니다.
8. **D(online δ) 오프라인 평가 방식:** batch 안에서 샘플별로 결정합니다. 계산한 뒤 재사용할 샘플만 골라 쓰고, FLOPs는 결정 결과로 계산합니다. batch 1(rollout)에서는 실제로 건너뜁니다.

## 5. dry-run 결과 (`results/dryrun_check.json`)

- 조건: Spatial task 0 init 0 rollout 1건, 9회 호출, 성공. 이 에피소드는 1단계 관측으로 그대로 씁니다.
- hook 경로, 오프라인 driver, 원본 `sample_actions`가 **비트 단위로 같습니다**(max abs 0).
- 저장한 rollout chunk가 오프라인 batch 1에서 **비트 단위로 재현됩니다**.
- 재사용 smoke test: step 1에서 18개 layer의 attention을 재사용하면 18칸이 재사용되고, 절감 4.1%, MSE 5.2e-6입니다.
- 메모리: batch 4에서 최대 8.2 GB.

## 6. 진행 중 관찰 (GPU1)

- `geom_exp/queue/spatial_B/run_A.sh`가 시작하지 못하고 있습니다. 이 스크립트는 `pgrep -f run_ext.sh`가 빌 때까지 기다리는데, 이를 띄운 상위 shell의 명령줄에 `run_ext.sh`라는 문자열이 들어 있어서 계속 일치합니다.
- 규칙대로 건드리지 않았습니다. 그 결과 지금 GPU1의 남은 사용자는 sbkim의 quantization 작업(33–35 GB)뿐이고, 여유 메모리가 14–15 GB라 유휴 기준에 못 미칩니다.
