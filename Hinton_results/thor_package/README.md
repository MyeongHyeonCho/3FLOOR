# π0.5 action expert 재사용 map: Thor latency 측정 패키지

π0.5(`lerobot/pi05_libero_finetuned`)의 action expert 연산을 학습 없이 줄이는 고정 map들을 Jetson Thor에서 latency만 재는 패키지입니다. 정확도(SR, action 오차)는 Hinton(RTX PRO 5000)에서 이미 쟀습니다. Thor에서는 **FLOPs 절감이 실제 시간 절감으로 이어지는지**만 봅니다.

map에 적힌 (step, layer, 모듈) 칸은 계산하지 않고, 같은 layer·모듈이 가장 최근에 계산한 출력을 다시 씁니다.
- 모듈은 `attn`(q/k/v proj ~ o_proj)과 `mlp` 두 가지입니다.
- adaRMS, gated residual, 입력 embedding, 출력 projection은 항상 계산합니다.

## 빠른 실행

```bash
# 1) 환경 (아래 "환경" 참고): lerobot 0.4.5 pi05 legacy + transformers fix/lerobot_openpi 브랜치 + aarch64 torch
# 2) ckpt: Hinton의 ~/.cache/huggingface/hub/models--lerobot--pi05_libero_finetuned (7.0 GB)를 같은 위치에 복사
export HF_HUB_OFFLINE=1

# 3) 먼저 짧은 목록(dense 7개 + map 12개, eager와 compile 각각)
LIST=core bash run_all.sh max-autotune 50
# 4) 시간이 되면 전체 목록(이미 끝난 것은 건너뜀)
bash run_all.sh max-autotune 50

cat results_thor/table.md
```

- 측정 중에는 Thor에서 다른 GPU 작업을 돌리지 않습니다.
- `max-autotune`이 너무 오래 걸리거나 실패하면 `max-autotune-no-cudagraphs`나 `default`로 다시 잽니다. 결과 표의 mode 열로 구분됩니다.
- 하나만 잴 때는 이렇게 합니다.
  ```bash
  python measure_latency.py --steps 10 --compile max-autotune --exact-opts const_time --out results_thor/S10+X__max-autotune.json
  python measure_latency.py --map maps/P_40.json --compile max-autotune --exact-opts const_time --out results_thor/P_40+X__max-autotune.json
  python measure_latency.py --map maps/M_40.json --synthetic   # sample_obs.pt를 못 읽을 때(무작위 입력, 같은 shape)
  ```

## 파일

| 파일 | 내용 |
|---|---|
| `run_all.sh` | dense S10~S4와 map 목록을 eager와 compile로 모두 재고 `results_thor/table.md`를 만듭니다. 이어서 돌릴 수 있습니다(끝난 JSON은 건너뜀). |
| `measure_latency.py` | 추론 1회를 VLM / expert / 전체로 나눠 CUDA event로 잽니다. 기본 50회이고, warm-up 5회는 뺍니다. |
| `pi05_reuse_map.py` | map을 적용하는 wrapper입니다. `apply_reuse_map(policy, load_map(path), compile_mode=None)`. `load_map`이 가드를 검사합니다. |
| `table.py` | `results_thor/*.json`을 markdown 표로 만듭니다. |
| `sample_obs.pt` | 실제 LIBERO-Spatial 관측 3개(전처리·토큰화 완료)와 고정 noise입니다. LIBERO와 tokenizer 없이 잴 수 있습니다. |
| `maps/*.json` | 고정 map 29개. 목록과 FLOPs 절감률은 `maps/INDEX.md`에 있습니다. |
| `maps/thor_list.txt` | 전체 목록(우선순위 순). `maps/thor_list_core.txt`는 짧은 목록입니다. |

## map 종류

절감률은 모두 dense 10-step action expert FLOPs 대비 명목값입니다(VLM 제외).

| 이름 | 단위 | 설명 |
|---|---|---|
| `S10`~`S4` | step | dense, step 수만 줄임(map 없음, `--steps`) |
| `P_xx` | step 통째 | 고른 step에서 18층 attn+mlp를 모두 재사용 |
| `M_xx` | 칸 (step, layer, 모듈) | 칸별 민감도 ÷ MAC으로 고른 map |
| `MD_xx` | 칸 | M과 같고, 목표를 평균 대신 중앙값으로 바꿈 |
| `G_xx` | 칸 | 실제 오차로 한 칸씩 고른 greedy map |
| `MBU_xx` | 칸 | M에 "MLP를 계산하는 step에서는 그보다 앞 layer의 민감 칸도 계산" 제약을 더함 |
| `L_xx` | (step, layer) | 한 layer의 attn+mlp를 묶어서 재사용 |
| `N7_s600`, `N7_s700` | 7-step + 칸 | 7-step 일정에 재사용 map을 얹은 DSE 점(60%, 70% 절감). step 0만 항상 계산하고 마지막 step도 재사용할 수 있음 |

가드: step 0과 마지막 step은 항상 계산하고, 같은 칸은 연속 2번까지만 재사용합니다. DSE 두 개만 위 표에 적은 예외가 있습니다.

## 환경

- **lerobot 0.4.5, pi05 legacy 소스.** adaRMS가 들어간 pi05 구현이 필요합니다. Hinton 경로는 `${ENV_ROOT}/lerobot_pi05_legacy/src`입니다.
- **transformers 4.53.3.** `git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi`, commit `dcddb970176382c0fcf4521b0c0e6fc15894dfe0`.
  - 이 브랜치의 Gemma에만 `GemmaRMSNorm(cond_dim)`과 `_gated_residual`이 있어서, 일반 transformers로는 돌지 않습니다.
- **torch.** Thor용 aarch64 빌드를 씁니다. Hinton은 2.10.0+cu128입니다. 버전은 `results_thor/env.txt`에 자동으로 기록됩니다.
- **필요 없는 것.** LIBERO, MuJoCo, PaliGemma tokenizer.

## 측정 정의

- **VLM ms**: 이미지 전처리 + prefix(SigLIP + Gemma 2B prefill, KV cache 생성)
- **expert ms**: noise에서 action chunk까지의 denoise 루프 전체
- **total ms**: VLM + expert. 정규화, tokenizer 같은 CPU 전처리는 빠집니다.
- batch 1이고, 입력 3개를 돌려 가며 씁니다. 중앙값, p90, 평균을 기록합니다.
- `+X`는 adaRMS 상수화(`const_time`)를 켠 결과입니다. 기본값은 10-step 기준선을 포함한 모든 config에 켜는 것입니다.
  - Hinton에서 결과가 비트 단위로 같음을 확인했습니다(20/20 호출).
  - `bash run_all.sh max-autotune 50 off`는 끈 상태로, `both`는 둘 다 잽니다.
- compile 모드에서는 prefix와 expert 루프를 따로 compile합니다. compile과 autotune 시간은 warm-up에 들어가고 측정에서 빠집니다(`warmup_and_compile_s`에 기록).

## 결과로 보내줄 것

- `results_thor/table.md`, `results_thor/*.json`, `results_thor/env.txt`
- 전원 모드(`nvpmodel -q`, `env.txt`에 자동 기록)와 `jetson_clocks` 사용 여부
- 측정 중 다른 GPU 작업이 없었는지

표의 "expert time saved vs S10" 열은 같은 mode, 같은 옵션의 S10 대비입니다. 이 열에서 step 축소(S9~S4)와 map을 비교합니다.
