# π0.5 action expert 모듈 재사용 map: Thor latency 측정 패키지

학습 없이(training-free) π0.5(`lerobot/pi05_libero_finetuned`)의 action expert 연산을 줄이는 고정 map입니다. 10번의 flow step 중 map에 적힌 (step, layer, 모듈) 칸은 계산하지 않고, 같은 layer·모듈이 가장 최근에 계산한 출력을 다시 씁니다. 모듈은 둘입니다.
- `attn`: q/k/v proj, RoPE, attention, o_proj까지의 branch 출력
- `mlp`: gate/up/down MLP 출력

adaRMS(step마다 바뀌는 scale/shift/gate), gated residual, 입력 embedding, 출력 projection은 항상 계산합니다. 그래서 재사용한 branch 출력에도 그 step의 gate가 곱해집니다.

map은 Hinton(RTX PRO 5000)에서 2단계 분석(Q3 칸별 민감도)으로 만들었습니다. 근거와 정확도 결과는 `../SUMMARY.md`에 있습니다. Thor에서는 latency만 잽니다.

## 파일

| 파일 | 내용 |
|---|---|
| `pi05_reuse_map.py` | map 적용 wrapper. `apply_reuse_map(policy, load_map(path), compile_mode=None)`. `policy.model.sample_actions`를 같은 denoise 루프의 함수형 구현으로 바꿉니다. map은 Python 상수로 펼쳐지고 cache는 지역 리스트라서 compile 그래프가 고정됩니다. |
| `measure_latency.py` | 추론 1회를 VLM / expert / 전체로 나눠 CUDA event로 잽니다. 기본 50회, warm-up 5회 제외, 중앙값·p90·평균. |
| `run_all.sh` | dense 10/8/6/4 step과 map 목록을 eager·compile로 모두 재고 `results_thor/table.md`를 만듭니다. 이어서 돌리기 가능(끝난 JSON은 건너뜀). |
| `table.py` | `results_thor/*.json` → markdown 표 |
| `maps/*.json` | 고정 map. `M_xx` = 민감도 map(expert FLOPs xx% 절감 목표), `U_rN` = N개 step에서 모든 layer의 attn+MLP 재사용(균일), `A_rN` = attention만, `Msim_xx` = 입력 변화 기반 map(참고용) |
| `maps/thor_list.txt` | (있으면) `run_all.sh`가 잴 map 이름 목록, 한 줄에 하나 |
| `sample_obs.pt` | 실제 LIBERO-Spatial 관측 3개(전처리·토큰화 완료) + 고정 noise. tokenizer와 LIBERO 없이 잴 수 있습니다. |
| `check_exact_opts.py` | Hinton 전용. 아래 "정확한 최적화 옵션"이 결과를 바꾸지 않는지 확인합니다. 결과: `../results/exact_opts_check.json` |
| `check_wrapper.py` | Hinton 전용. 같은 결과가 나오는지 확인합니다(빈 map = lerobot 원본, map = 분석 hook, compile 대 eager). exp2의 `x2core.py`와 `obs/`가 필요합니다. |

## 환경

Hinton에서 확인한 버전입니다. Thor에서는 aarch64용 torch를 쓰고, 버전은 `results_thor/env.txt`에 자동으로 기록됩니다.

- **lerobot 0.4.5, pi05 legacy 소스.** Hinton 경로: `~/shchoi_env_261129/lerobot_pi05_legacy/src`. adaRMS가 들어간 pi05 구현이 필요합니다.
- **transformers 4.53.3.** `git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi`, commit `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`. 이 브랜치의 Gemma에만 `GemmaRMSNorm(cond_dim)`과 `_gated_residual`이 있습니다. 일반 transformers로는 돌지 않습니다.
- **torch.** Hinton은 2.10.0+cu128입니다.
- **ckpt.** `lerobot/pi05_libero_finetuned`, HF cache 7.0 GB. Hinton의 `~/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned`를 그대로 복사하고 `HF_HUB_OFFLINE=1`로 실행하면 됩니다.
- **latency에 필요 없는 것.** LIBERO, MuJoCo, PaliGemma tokenizer.

## 실행

```bash
cd thor
# 전체 sweep: dense S10/S8/S6/S4 + map 목록, eager와 compile(max-autotune) 각각,
# 세 번째 인자: on(기본) = 10-step 기준선을 포함한 모든 config에 adaRMS 상수화(+X)를 똑같이 켜고 잽니다(12-04 결정).
#   off = lerobot 원래 경로, both = 둘 다(시간 두 배). 표의 절감률은 같은 옵션의 S10 대비입니다.
# +X에 쓰는 옵션은 환경변수 EXACT(기본 const_time = expert 쪽만, 이번 과제 범위). VLM 쪽까지: EXACT=all
# maps/thor_list.txt에 P_40, P_60(step 단위 재사용, 7단계)이 Hinton 7단계 A가 끝나면 추가됩니다.
bash run_all.sh max-autotune 50
cat results_thor/table.md

# 하나씩
python measure_latency.py --steps 10 --compile max-autotune --out results_thor/S10__max-autotune.json
python measure_latency.py --steps 6  --compile max-autotune --out results_thor/S6__max-autotune.json
python measure_latency.py --map maps/M_40.json --compile max-autotune --out results_thor/M_40__max-autotune.json
python measure_latency.py --map maps/final_map.json --compile max-autotune --exact-opts all --out results_thor/final_map+X__max-autotune.json
python measure_latency.py --map maps/M_40.json --synthetic   # sample_obs.pt를 못 읽을 때(무작위 입력, 같은 shape)
```

compile 관련 주의:
- prefix(VLM)와 expert 루프를 따로 compile하므로 둘을 따로 잴 수 있습니다.
- CUDA graph를 쓰는 모드(`max-autotune`, `reduce-overhead`)에서는 호출 결과가 CUDA graph 버퍼에 남고, 다음 호출이 그 버퍼를 덮어씁니다.
  - 그래서 wrapper는 호출마다 `torch.compiler.cudagraph_mark_step_begin()`을 부르고, prefix 출력(pad mask, KV cache 약 18 MB, 추정)과 expert 출력을 복사합니다. 이 복사 시간도 측정에 포함됩니다.
  - 고치기 전 버전은 Hinton에서 "accessing tensor output of CUDAGraphs that has been overwritten" 에러로 실패했습니다.
  - 수정본의 확인 결과는 `../results/thor_wrapper_check_v2.json`에 있습니다.
- 첫 호출의 compile과 autotune은 warm-up에 포함되고 측정에서 빠집니다. 걸린 시간은 `warmup_and_compile_s`에 기록됩니다.
- `max-autotune`이 Thor에서 너무 오래 걸리거나 실패하면 `max-autotune-no-cudagraphs` 또는 `default`로 다시 잽니다. 이때 표의 mode 열로 구분합니다.

## 정확한 최적화 옵션 (`--exact-opts all`)

재사용 map과 별개로, 수학적으로 결과를 바꾸지 않는 최적화 세 가지입니다. 기본은 꺼져 있고 `--exact-opts`로 켭니다. 표에서는 이름 뒤 `+X`와 `exact opts` 열(T/C/L)로 구분합니다.

이번 과제의 범위는 action expert입니다. 그래서 `run_all.sh`는 기본으로 expert 쪽 옵션 `const_time`(T)만 켭니다. prefix가 968 token 그대로이므로 expert attention 비용과 map의 FLOPs 절감 계산 전제가 분석 때와 같습니다. VLM 쪽 두 옵션(C, L)은 참고용으로 남겨 두었습니다(`EXACT=all`).

| 옵션 | 무엇을 없애나 | 왜 결과가 같은가 |
|---|---|---|
| `const_time` | step마다 하던 time MLP와 adaRMS modulation 계산(37개 norm의 `dense(cond)`, float32 weight 약 466 MB/step, 추정) | adaRMS 입력은 timestep에만 의존하고(`adarms_cond = time_mlp(sinusoid(t))`), 10개 timestep은 고정입니다. 그래서 적용할 때 한 번 계산한 표(10 × 37 × 3072 float32, 4.5 MB)로 바꿉니다. suffix mask·position·4D mask도 호출마다 한 번만 만듭니다. |
| `drop_empty_cams` | 빈 카메라 슬롯(이 ckpt는 `empty_cameras: 1`, -1로 채운 이미지)의 SigLIP과 prefill 256 token | mask가 0인 token은 어떤 query도 보지 않고 position id도 늘리지 않습니다. |
| `trim_lang` | 언어 token 뒤쪽 padding(LIBERO는 200 중 136–156개가 유효). 16의 배수로 자릅니다. | 위와 같습니다. |

- prefix 길이는 968에서 약 656–672로 줄어듭니다. expert의 attention도 짧아진 prefix KV를 봅니다.
- GEMM shape이 바뀌므로 bf16 반올림 수준의 차이는 날 수 있습니다. Hinton에서 잰 차이는 `check_exact_opts.py` 결과에 있습니다.
- 언어 길이 bucket마다 compile 그래프가 따로 만들어집니다(`dynamic=False`). warm-up 5회가 `sample_obs.pt` 입력 3개를 모두 돌므로 측정 구간에서는 다시 compile하지 않습니다.
- 빈 카메라 판정과 언어 길이 계산은 compile 밖에서(eager) 하고, 작은 host 동기화가 몇 번 들어갑니다. 이 시간도 VLM ms에 포함됩니다.

## 측정 정의

- **VLM ms**: 이미지 전처리 + prefix(SigLIP + Gemma 2B prefill, KV cache 생성)
- **expert ms**: noise에서 action chunk까지의 denoise 루프 전체(action expert 18 layer × step 수, 출력 projection 포함)
- **total ms**: VLM + expert. 정규화와 tokenizer 같은 CPU 전처리는 빠집니다.
- batch 1, 같은 입력 3개를 돌려 가며 씁니다.

## map 형식과 가드

```json
{"num_steps": 10,
 "map": {"1": {"0": ["attn", "mlp"], "5": ["mlp"]}, "3": {"0": ["attn"]}},
 "guards": {"always_compute_steps": [0, 9], "max_consecutive_reuse": 2}}
```

- 키는 step 번호(0 = t=1.0)와 layer 번호(0–17)입니다.
- 가드:
  - step 0과 마지막 step은 항상 계산합니다.
  - 같은 칸은 연속 2번까지만 재사용합니다.
- `load_map`이 가드를 검사하고, 어기면 예외를 냅니다.

계산 기준(추정 아님, `../00_recon.md` §3의 MAC 계산):
- 이 가드 아래에서 expert FLOPs 절감 상한은 59.6%이고, attention만 재사용할 때 상한은 24.7%입니다.
- map JSON의 `saved_nominal`은 action expert FLOPs 기준 절감률입니다. VLM은 포함하지 않습니다.

## Hinton에서 확인한 것

- 빈 map을 eager로 돌린 결과는 lerobot `sample_actions`와 비트 단위로 같습니다(3개 호출).
- map을 적용한 결과는 분석에 쓴 hook 구현과 비트 단위로 같습니다(3개 호출).
- compile 대 eager 차이와 compile 가능 여부는 `../results/thor_wrapper_check.json`에 있습니다(3단계 시작 전에 자동 실행).
- 정확한 최적화 옵션(`../results/exact_opts_check.json`, test 20호출, eager, RTX PRO 5000):
  - `const_time`: 20/20 호출에서 비트 단위로 같습니다. Thor 기본 설정(`EXACT=const_time`)은 정확도에 영향이 없습니다.
  - `drop_empty_cams`, `trim_lang`: 중앙값 MSE 약 1e-5(bf16 반올림 수준)입니다. 다만 `drop_empty_cams`는 1개 호출(Spatial `t2_i1_c6`)에서 1.2e-2로 튀었습니다. 이 호출은 재사용 분석에서도 오차가 튀던 경계 상태(action이 두 모드로 갈리는 상태로 추정)입니다. 작은 섭동에도 다른 모드로 넘어갑니다. compile 대 eager에서도 같은 호출이 1.1e-2로 튑니다.
  - 그래서 VLM 쪽 옵션은 "수학적으로는 같지만, 경계 상태에서는 결과가 갈릴 수 있음"으로 보고 기본으로 끕니다.

## Thor 결과로 보고할 것

다음을 Hinton 쪽 `results/thor/`로 가져옵니다.
- `results_thor/table.md`, `results_thor/*.json`, `results_thor/env.txt`
- 측정 중 Thor에 다른 GPU 작업이 없었는지
- 전원 모드(`nvpmodel -q`)와 `jetson_clocks` 사용 여부

FLOPs 절감이 실제 시간 절감으로 이어지는지는 "expert time saved vs S10" 열(같은 mode, 같은 옵션의 S10 대비)로 봅니다. step 축소(S8/S6/S4)와 map을 같은 열에서 비교합니다. 정확한 최적화 옵션까지 합친 효과는 마지막 열(옵션 없는 S10 대비 전체 시간 절감)로 봅니다.

## 빠른 시작 (Thor, git clone 후)

```bash
git clone https://github.com/MyeongHyeonCho/3FLOOR.git && cd 3FLOOR
bash thor/setup_thor.sh          # lerobot@cbc8bfb2 + transformers@dcddb97 + 체크포인트
source thor/.venv/bin/activate
cd thor && bash run_all.sh max-autotune 50
```

- adaRMS는 upstream lerobot의 `modeling_pi05.py`에 이미 있습니다. 별도 vendor하지 않습니다.
- Hinton 포크(`~/shchoi_env_261129/lerobot_pi05_legacy`)의 `modeling_pi05.py`에는 `PI05_VARCHUNK` 실험 코드(97줄, 환경변수 opt-in)가 더 있습니다. 우리 wrapper는 그 코드를 쓰지 않으므로 upstream으로 충분하다고 판단했습니다.
- Thor에서 upstream 기준으로 bit-equal 확인(`check_wrapper.py`)을 먼저 돌려 주세요. Hinton 포크 기준 확인 결과와 같은지 보는 단계입니다.
