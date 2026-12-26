# exp2: π0.5 action expert 모듈 출력 재사용 vs step 축소

갱신: 2026-12-05 17:24 KST. 마지막 STATUS: `[12-05 17:24:42] run_stage9b.sh: START (revised stage 9; GPU gate util <= 10 % and free >= 10 GB on both GPUs)`

모든 수치는 lerobot/pi05_libero_finetuned(bf16), GPU1 RTX PRO 5000 기준입니다. 측정 조건은 각 표에 적었습니다. FLOPs는 action token 기준 계산값입니다(`00_recon.md` §3).

## 0단계 정찰
`00_recon.md`: 코드 구조, 모듈별 FLOPs, 계획 수정점(재사용 칸 = attn branch / MLP, 가드 상한 59.6%, A 상한 24.7%, batch 수치 잡음).

## 1단계 기준선 + 관측
A / B8 / C9 기준선(Spatial 2 task × 10 init, eager): 모두 20/20. expert ms A 184.4 → B8 148.9(−19%) → C9 161.2(−13%). `../results/SUMMARY.md` 참고.

- 저장한 추론 호출 693개 / 에피소드 35개 (`obs/`, 이미지 uint8, noise 고정)
  - libero_spatial: 에피소드 20개, 성공 20/20, 호출 208개
  - libero_10: 에피소드 15개, 성공 12/15, 호출 485개
- 분석 집합: suite별 140개 무작위(seed 0) → train 140 / test 140

## 2단계 오프라인 분석
### Q1 시간 분해
- Q1 미측정. GPU1에 sbkim 작업이 계속 상주해 엄격 규칙으로는 못 쟀고, 완화 규칙(상주 프로세스 SM 0% 확인)으로 시작했다가 사용자 결정(12-04 16:20)으로 취소했습니다. latency는 Thor에서 잽니다(4단계). 기록: `results/q1_timing_strict_not_measured.json`, STATUS.

### Q2–Q4
관측: Q2 280개 호출(전체 분석 집합), Q3 20개(train, suite별 절반). eager, batch 10, GPU1.

| 지표 | 값 |
|---|---|
| **G1** Spearman(c = modulation 후 입력 변화, b = 출력 변화), attn+MLP branch, 샘플 단위 | **0.758** (n=90720) → 통과(≥0.6): online δ 진행 |
| Spearman(c, b) qkv / 참고: 정규화 전 입력(raw) | 0.893 / 0.641 |
| Spearman(c, b) core / 참고: 정규화 전 입력(raw) | 0.750 / 0.588 |
| Spearman(c, b) o_proj / 참고: 정규화 전 입력(raw) | 0.701 / 0.573 |
| Spearman(c, b) mlp / 참고: 정규화 전 입력(raw) | 0.911 / 0.807 |
| attn: Spearman(a = 출력 cosine, 민감도) 샘플 / 칸 평균 | -0.263 / -0.244 |
| attn: Spearman(c, 민감도) 샘플 / 칸 평균 | 0.398 / 0.332 |
| mlp: Spearman(a = 출력 cosine, 민감도) 샘플 / 칸 평균 | -0.399 / -0.407 |
| mlp: Spearman(c, 민감도) 샘플 / 칸 평균 | 0.340 / 0.276 |
| 평균 민감도(MSE) attn / mlp | 4.55e-06 / 2.16e-05 |
| MAC당 민감도 attn / mlp | 1.02e-14 / 3.43e-14 |
| 출력 cosine 평균 (qkv / core / o_proj / mlp) | 0.9957 / 0.9899 / 0.9900 / 0.9879 |
| step별 평균 민감도 k=1..9 | 1.2e-06, 1.2e-06, 1.3e-06, 1.4e-06, 1.7e-06, 2.4e-06, 3.7e-06, 9.8e-06, 9.5e-05 |
| 민감도 낮은 layer 5 / 높은 layer 5 | 5, 6, 4, 8, 12 / 16, 2, 17, 0, 1 |

그림: `figs/q2_cos_out.png`, `figs/q2_rel_out.png`, `figs/q2_rel_in_mod.png` (모듈별 step×layer 평균·표준편차), `figs/q3_sensitivity.png` (칸별 민감도)

Q4 (test 140개 호출, eager, batch 10). MSE = 10-step 원본 대비 action chunk(50×7, 정규화) MSE, 평균 ± 95% CI. 참고: batch 구성만 바꿔도 생기는 bf16 차이 2.6e-05.

| 절감 목표 | 정책 | config | 실제 FLOPs 절감 | 평균 MSE ± 95% CI | S 대비 평균 차이(짝, 95% CI) | 중앙값 MSE | S보다 낮은 호출 비율 | 중앙 log10(MSE/S) |
|---|---|---|---|---|---|---|---|---|
| 20% | S | S8 | 20.0% | 1.50e-04 ± 1.7e-04 | - | 5.53e-05 | - | - |
| 20% | U | U_r2 | 19.9% | 2.15e-04 ± 2.1e-04 | +6.51e-05 ± 2.7e-04 | 1.74e-05 | 88% ± 5 | -0.51 |
| 20% | A | A_r5 | 20.6% | 6.87e-04 ± 3.1e-04 | +5.37e-04 ± 3.5e-04 (높음) | 2.74e-04 | 4% ± 3 | +0.68 |
| 20% | M | M_20 | 20.1% | 4.42e-04 ± 3.5e-04 | +2.92e-04 ± 2.9e-04 | 1.45e-05 | 78% ± 7 | -0.57 |
| 20% | Msim | Msim_20 | 20.3% | 7.01e-04 ± 4.7e-04 | +5.51e-04 ± 4.3e-04 (높음) | 1.29e-04 | 14% ± 6 | +0.37 |
| 20% | D | D_0.1077 | 17.2% | 2.78e-04 ± 2.7e-04 | +1.28e-04 ± 3.1e-04 | 2.59e-05 | 78% ± 7 | -0.33 |
| 40% | S | S6 | 40.0% | 2.82e-04 ± 8.4e-05 | - | 2.09e-04 | - | - |
| 40% | U | U_r4 | 39.7% | 4.98e-04 ± 3.3e-04 | +2.16e-04 ± 2.9e-04 | 7.10e-05 | 89% ± 5 | -0.46 |
| 40% | M | M_40 | 40.1% | 5.16e-04 ± 3.8e-04 | +2.34e-04 ± 3.6e-04 | 5.09e-05 | 89% ± 5 | -0.58 |
| 40% | Msim | Msim_40 | 40.2% | 1.84e-03 ± 6.0e-04 | +1.56e-03 ± 5.6e-04 (높음) | 6.86e-04 | 3% ± 3 | +0.51 |
| 40% | D | D_0.1991 | 44.7% | 1.23e-03 ± 5.7e-04 | +9.52e-04 ± 5.4e-04 (높음) | 2.63e-04 | 39% ± 8 | +0.12 |
| 60% | S | S4 | 60.0% | 9.84e-04 ± 2.9e-04 | - | 6.59e-04 | - | - |
| 60% | U | U_r6 | 59.6% | 1.25e-03 ± 3.5e-04 | +2.65e-04 ± 2.1e-04 (높음) | 6.93e-04 | 46% ± 8 | +0.02 |
| 60% | M | M_60 | 59.6% | 1.25e-03 ± 3.5e-04 | +2.65e-04 ± 2.1e-04 (높음) | 6.93e-04 | 46% ± 8 | +0.02 |
| 60% | Msim | Msim_60 | 59.6% | 1.25e-03 ± 3.5e-04 | +2.65e-04 ± 2.1e-04 (높음) | 6.93e-04 | 46% ± 8 | +0.02 |
| 60% | D | D_0.5 | 59.6% | 1.25e-03 ± 3.5e-04 | +2.65e-04 ± 2.1e-04 (높음) | 6.93e-04 | 46% ± 8 | +0.02 |

**G2 (미리 정한 기준: 평균 MSE, 짝 95% CI)**: M 또는 D가 S보다 낮은 지점 없음 → 실패.
**G2 보조 (중앙값·호출별 승률, MSE 분포 꼬리가 두꺼워 추가)**: 통과 — M/D가 대부분의 짝 호출에서 S보다 낮음. 평균은 소수 호출의 큰 오차가 좌우합니다(config별 상위 5% 호출이 평균에서 차지하는 비중: S6 29%, U_r4 81%, M_40 82%, S4 31%).
그림: `figs/q4_pareto.png` (왼쪽 평균 ± 95% CI, 오른쪽 중앙값)

가산성 점검(계산값): 단일 칸 민감도(Q3) 합으로 예측한 MSE 대 실제 평균 MSE. '연속 2번째 칸' = 바로 앞 step도 재사용해서 더 오래된 출력을 쓰는 칸.

| map | 칸 수 | 연속 2번째 칸 | 예측(합) | 실제 평균 | 실제/예측 |
|---|---|---|---|---|---|
| U_r2 | 72 | 0 | 1.33e-04 | 2.15e-04 | 1.6× |
| U_r4 | 144 | 0 | 2.84e-04 | 4.98e-04 | 1.8× |
| U_r6 | 216 | 108 | 6.86e-04 | 1.25e-03 | 1.8× |
| M_10 | 31 | 7 | 3.50e-05 | 2.17e-04 | 6.2× |
| M_20 | 62 | 27 | 7.44e-05 | 4.42e-04 | 5.9× |
| M_40 | 142 | 64 | 1.78e-04 | 5.16e-04 | 2.9× |
| M_60 | 216 | 108 | 6.86e-04 | 1.25e-03 | 1.8× |
| A_r5 | 90 | 36 | 1.47e-04 | 6.87e-04 | 4.7× |


## 3단계 폐루프 SR (Spatial 10 task × init 0–9, libero_10 task 0/8/9 × init 0–19, config 간 같은 seed·noise, GPU1, mode는 표에 표기)
선택 규칙: G2 (pre-registered: mean MSE, paired 95% CI) FAILED, but M/D beats S on most paired calls (median / win rate) -> heavy-tailed errors; the G2-pass set is evaluated so SR decides. base10 (10-step baseline); S6 (step reduction 40 %); S4 (step reduction 60 %); M_40 (better of M/D at 40 %); U_r4 (better of U/A at 40 % (A cannot reach 40 %: max 24.7 %)); M_60 (better of M/D at 60 %)

compile 확인(고정 map wrapper, max-autotune): 실패 → eager (Error: accessing tensor output of CUDAGraphs that has been overwritten by a subsequent run. Stack trace: File "/home/tykim/pi05_attn_reuse_project/exp2_module_reuse/thor/pi05_reuse_map.py", line 91, i)

| config | mode | 명목 절감 | Spatial SR | libero_10 SR | 짝 비교 vs 같은 mode 10-step: base성공→실패 / base실패→성공 | 성공 ep 평균 호출 수 / 길이 |
|---|---|---|---|---|---|---|
| base10 | eager | 0.0% | 97/100 | 50/60 (t0 17/20, t8 14/20, t9 19/20) | - | 17.1 / 167 |
| S6 | eager | 40.0% | 97/100 | 50/60 (t0 18/20, t8 13/20, t9 19/20) | 6 / 6 (n=160, McNemar p=1.00) | 17.0 / 166 |
| S4 | eager | 60.0% | 96/100 | 52/60 (t0 18/20, t8 15/20, t9 19/20) | 6 / 7 (n=160, McNemar p=1.00) | 17.4 / 170 |
| M_40 | eager | 40.1% | 98/100 | 56/60 (t0 18/20, t8 18/20, t9 20/20) | 1 / 8 (n=160, McNemar p=0.04) | 18.0 / 176 |
| U_r4 | eager | 39.7% | 99/100 | 52/60 (t0 18/20, t8 16/20, t9 18/20) | 5 / 9 (n=160, McNemar p=0.42) | 17.4 / 169 |
| M_60 | eager | 59.6% | 98/100 | 53/60 (t0 18/20, t8 17/20, t9 18/20) | 3 / 7 (n=160, McNemar p=0.34) | 17.5 / 171 |

실패 에피소드 기록(config별 처음 3개, 실행 중 저장):
- base10: libero_spatial_t5_i3 (steps 280, calls 28, gripper 전환 6회), GIF `results/stage3/base10/fail_libero_spatial_t5_i3.gif`
- base10: libero_spatial_t5_i4 (steps 280, calls 28, gripper 전환 21회), GIF `results/stage3/base10/fail_libero_spatial_t5_i4.gif`
- base10: libero_spatial_t5_i5 (steps 280, calls 28, gripper 전환 4회), GIF `results/stage3/base10/fail_libero_spatial_t5_i5.gif`
- S6: libero_spatial_t4_i2 (steps 280, calls 28, gripper 전환 32회), GIF `results/stage3/S6/fail_libero_spatial_t4_i2.gif`
- S6: libero_spatial_t5_i5 (steps 280, calls 28, gripper 전환 11회), GIF `results/stage3/S6/fail_libero_spatial_t5_i5.gif`
- S6: libero_spatial_t5_i7 (steps 280, calls 28, gripper 전환 8회), GIF `results/stage3/S6/fail_libero_spatial_t5_i7.gif`
- S4: libero_spatial_t0_i1 (steps 280, calls 28, gripper 전환 8회), GIF `results/stage3/S4/fail_libero_spatial_t0_i1.gif`
- S4: libero_spatial_t4_i2 (steps 280, calls 28, gripper 전환 22회), GIF `results/stage3/S4/fail_libero_spatial_t4_i2.gif`
- S4: libero_spatial_t5_i3 (steps 280, calls 28, gripper 전환 12회), GIF `results/stage3/S4/fail_libero_spatial_t5_i3.gif`
- M_40: libero_spatial_t5_i3 (steps 280, calls 28, gripper 전환 12회), GIF `results/stage3/M_40/fail_libero_spatial_t5_i3.gif`
- M_40: libero_spatial_t5_i4 (steps 280, calls 28, gripper 전환 8회), GIF `results/stage3/M_40/fail_libero_spatial_t5_i4.gif`
- M_40: libero_10_t0_i14 (steps 520, calls 52, gripper 전환 41회), GIF `results/stage3/M_40/fail_libero_10_t0_i14.gif`
- U_r4: libero_spatial_t4_i2 (steps 280, calls 28, gripper 전환 26회), GIF `results/stage3/U_r4/fail_libero_spatial_t4_i2.gif`
- U_r4: libero_10_t0_i14 (steps 520, calls 52, gripper 전환 56회), GIF `results/stage3/U_r4/fail_libero_10_t0_i14.gif`
- U_r4: libero_10_t0_i18 (steps 520, calls 52, gripper 전환 4회), GIF `results/stage3/U_r4/fail_libero_10_t0_i18.gif`
- M_60: libero_spatial_t5_i3 (steps 280, calls 28, gripper 전환 9회), GIF `results/stage3/M_60/fail_libero_spatial_t5_i3.gif`
- M_60: libero_spatial_t5_i7 (steps 280, calls 28, gripper 전환 11회), GIF `results/stage3/M_60/fail_libero_spatial_t5_i7.gif`
- M_60: libero_10_t0_i14 (steps 520, calls 52, gripper 전환 56회), GIF `results/stage3/M_60/fail_libero_10_t0_i14.gif`

10-step은 성공했는데 config가 실패한 에피소드(같은 seed·noise로 재실행해 GIF 저장, `results/stage3/<config>/discordant/`):
- M_40 libero_10_t0_i18: config 성공=False (steps 520, gripper 전환 17회), 10-step 성공=True (steps 324); 기록 재현 True/True; GIF `M_40/discordant/fail_libero_10_t0_i18.gif`, `M_40/discordant/base10_same_episode/fail_libero_10_t0_i18.gif`
- M_60 libero_10_t0_i18: config 성공=False (steps 520, gripper 전환 10회), 10-step 성공=True (steps 324); 기록 재현 True/True; GIF `M_60/discordant/fail_libero_10_t0_i18.gif`, `M_60/discordant/base10_same_episode/fail_libero_10_t0_i18.gif`
- M_60 libero_10_t9_i7: config 성공=False (steps 520, gripper 전환 4회), 10-step 성공=True (steps 237); 기록 재현 True/True; GIF `M_60/discordant/fail_libero_10_t9_i7.gif`, `M_60/discordant/base10_same_episode/fail_libero_10_t9_i7.gif`
- S4 libero_10_t0_i18: config 성공=False (steps 520, gripper 전환 8회), 10-step 성공=True (steps 324); 기록 재현 True/True; GIF `S4/discordant/fail_libero_10_t0_i18.gif`, `S4/discordant/base10_same_episode/fail_libero_10_t0_i18.gif`
- S4 libero_10_t8_i10: config 성공=False (steps 520, gripper 전환 2회), 10-step 성공=True (steps 383); 기록 재현 True/True; GIF `S4/discordant/fail_libero_10_t8_i10.gif`, `S4/discordant/base10_same_episode/fail_libero_10_t8_i10.gif`
- S6 libero_10_t0_i18: config 성공=False (steps 520, gripper 전환 21회), 10-step 성공=True (steps 324); 기록 재현 True/True; GIF `S6/discordant/fail_libero_10_t0_i18.gif`, `S6/discordant/base10_same_episode/fail_libero_10_t0_i18.gif`
- S6 libero_10_t8_i8: config 성공=False (steps 520, gripper 전환 4회), 10-step 성공=True (steps 409); 기록 재현 True/True; GIF `S6/discordant/fail_libero_10_t8_i8.gif`, `S6/discordant/base10_same_episode/fail_libero_10_t8_i8.gif`
- U_r4 libero_10_t0_i18: config 성공=False (steps 520, gripper 전환 4회), 10-step 성공=True (steps 324); 기록 재현 True/True; GIF `U_r4/discordant/fail_libero_10_t0_i18.gif`, `U_r4/discordant/base10_same_episode/fail_libero_10_t0_i18.gif`
- U_r4 libero_10_t8_i8: config 성공=False (steps 520, gripper 전환 6회), 10-step 성공=True (steps 409); 기록 재현 True/True; GIF `U_r4/discordant/fail_libero_10_t8_i8.gif`, `U_r4/discordant/base10_same_episode/fail_libero_10_t8_i8.gif`

그림: `figs/stage3_sr.png` (config별 성공률과 Wilson 95% CI; 오른쪽은 task 8, 재현 init 포함)

### 3단계 재현: 평가에 안 쓴 초기 상태 (libero_10 task 8, init 20–49, eager, 같은 seed 규칙)
M_40이 task 8에서 base10보다 높게 나온 것(18/20 대 14/20)이 우연인지 확인하는 추가 실험입니다.
| config | mode | 명목 절감 | Spatial SR | libero_10 SR | 짝 비교 vs 같은 mode 10-step: base성공→실패 / base실패→성공 | 성공 ep 평균 호출 수 / 길이 |
|---|---|---|---|---|---|---|
| base10 | eager | 0.0% | - | 23/30 (t8 23/30) | - | 41.2 / 407 |
| S6 | eager | 40.0% | - | 25/30 (t8 25/30) | 2 / 4 (n=30, McNemar p=0.69) | 40.9 / 405 |
| M_40 | eager | 40.1% | - | 26/30 (t8 26/30) | 1 / 4 (n=30, McNemar p=0.38) | 40.5 / 401 |

실패 에피소드 기록(config별 처음 3개, 실행 중 저장):
- base10: libero_10_t8_i21 (steps 520, calls 52, gripper 전환 8회), GIF `results/stage3/base10/fail_libero_10_t8_i21.gif`
- base10: libero_10_t8_i24 (steps 520, calls 52, gripper 전환 6회), GIF `results/stage3/base10/fail_libero_10_t8_i24.gif`
- base10: libero_10_t8_i28 (steps 520, calls 52, gripper 전환 7회), GIF `results/stage3/base10/fail_libero_10_t8_i28.gif`
- S6: libero_10_t8_i21 (steps 520, calls 52, gripper 전환 3회), GIF `results/stage3/S6/fail_libero_10_t8_i21.gif`
- S6: libero_10_t8_i33 (steps 520, calls 52, gripper 전환 8회), GIF `results/stage3/S6/fail_libero_10_t8_i33.gif`
- S6: libero_10_t8_i36 (steps 520, calls 52, gripper 전환 5회), GIF `results/stage3/S6/fail_libero_10_t8_i36.gif`
- M_40: libero_10_t8_i21 (steps 520, calls 52, gripper 전환 14회), GIF `results/stage3/M_40/fail_libero_10_t8_i21.gif`
- M_40: libero_10_t8_i24 (steps 520, calls 52, gripper 전환 4회), GIF `results/stage3/M_40/fail_libero_10_t8_i24.gif`
- M_40: libero_10_t8_i41 (steps 520, calls 52, gripper 전환 2회), GIF `results/stage3/M_40/fail_libero_10_t8_i41.gif`

## 4단계 Thor 전달물
`thor/`: `pi05_reuse_map.py`(map 적용 wrapper, 함수형·compile 대응), `measure_latency.py`(VLM/expert/전체 ms), `run_all.sh` + `table.py`(Thor sweep), `check_wrapper.py`, `README.md`, `maps/`(Q4 map 전부), `sample_obs.pt`.
Hinton 확인: 빈 map = lerobot 원본과 비트 단위 동일, map 적용 = 분석 hook과 비트 단위 동일(eager).
- 최종 고정 map: `results/final_map.json` = `thor/maps/final_map.json` (final_map (= M_40), 명목 expert FLOPs 절감 40.1%, 재사용 칸 142개, step별 {'1': 36, '2': 31, '3': 2, '4': 28, '5': 22, '6': 3, '7': 13, '8': 7}). 선정 근거: 40 % expert-FLOPs point: lowest median action MSE vs 10-step (Q4 test, 89 % of calls below S6; mean MSE higher than S6 because of a few tail calls) and closed-loop SR not below 10-step (154/160 vs 147/160, eager, GPU1); the SR gain on libero_10 task 8 did not replicate significantly on unseen inits 20-49 (26/30 vs 23/30, p=0.38)
- compile 1차 확인(3단계 시작 시): 실패(CUDA graph 출력 덮어쓰기: prefix 출력이 다음 compile 함수로 넘어감) → 3단계는 eager.
- compile 2차 확인(wrapper 수정: 호출마다 cudagraph step 표시 + 출력 복사), max-autotune: 성공, eager 대비 max|Δ| 6.6e-02, MSE 7.9e-05, 반복 호출 동일 True, sample_actions 48.5 ms(경합 있음, 참고값)
- compile 2차 확인(wrapper 수정: 호출마다 cudagraph step 표시 + 출력 복사), max-autotune-no-cudagraphs: 성공, eager 대비 max|Δ| 6.6e-02, MSE 7.9e-05, 반복 호출 동일 True, sample_actions 68.7 ms(경합 있음, 참고값)
- 정확한 최적화 옵션 확인(`thor/check_exact_opts.py`, test 20호출, eager): const_time(adaRMS·time 상수화) 비트 동일 20/20; drop_empty_cams MSE 중앙값 9.4e-06, 최대 1.2e-02(경계 상태 1호출); trim_lang 중앙값 7.3e-06, 최대 1.5e-04. 범위가 action expert로 정해져 Thor 기본은 const_time만 켭니다.

## 5단계 threshold sweep (사용자 요청 12-04: 가드를 풀고 생략을 늘려 정확도 최적점 찾기)
기준(λ 하나): reuse (k,l,m) iff Q3 sensitivity / cell MACs < lambda; step 0 always computed; no consecutive limit. Mx = 연속 재사용 제한 없음, Mg = 같은 기준 + 그 절감률에 필요한 최소 연속 제한(2/3/4/없음 → 상한 59.6/69.5/79.5/89.4%).
조건: offline, eager, GPU1 RTX PRO 5000, 140 test calls (Spatial 70 + libero_10 70), batch 10, same noise; MSE = per-call action MSE (50 x 7, normalized) vs 10-step.

| 절감 | S median / mean | Mg median / mean (S보다 낮은 호출 비율) | Mx median / mean (비율) | U median / mean (비율) |
|---|---|---|---|---|
| 10% | 1.8e-05 / 1.1e-04 | 3.5e-06 / 2.2e-04 (86%) | 4.1e-06 / 3.7e-04 (84%) | 6.7e-06 / 1.5e-04 (91%) |
| 20% | 5.5e-05 / 1.5e-04 | 1.5e-05 / 4.4e-04 (78%) | 6.3e-05 / 1.2e-03 (40%) | 1.7e-05 / 2.2e-04 (88%) |
| 30% | 1.0e-04 / 1.4e-04 | 2.4e-05 / 4.8e-04 (84%) | 2.9e-04 / 1.7e-03 (20%) | 1.1e-04 / 3.1e-04 (46%) |
| 40% | 2.1e-04 / 2.8e-04 | 5.2e-05 / 5.2e-04 (89%) | 3.7e-04 / 1.9e-03 (31%) | 7.1e-05 / 5.0e-04 (89%) |
| 50% | 3.7e-04 / 5.6e-04 | 1.6e-04 / 5.7e-04 (86%) | 5.1e-04 / 2.1e-03 (37%) | 2.2e-04 / 6.1e-04 (78%) |
| 60% | 6.6e-04 / 9.8e-04 | 6.8e-04 / 1.2e-03 (46%) | 8.6e-04 / 3.1e-03 (40%) | 6.9e-04 / 1.2e-03 (46%) |
| 70% | 1.2e-03 / 1.6e-03 | 1.7e-03 / 2.3e-03 (14%) | 2.5e-03 / 5.3e-03 (14%) | 1.2e-02 / 1.3e-02 (0%) |
| 80% | 2.8e-03 / 3.6e-03 | 2.4e-02 / 2.5e-02 (0%) | 6.4e-03 / 9.5e-03 (3%) | 2.4e-02 / 2.5e-02 (0%) |
| 90% | 5.8e-03 / 9.5e-03 | 2.6e-01 / 2.6e-01 (0%) | 2.6e-01 / 2.6e-01 (0%) | 2.6e-01 / 2.6e-01 (0%) |

그림: `figs/sweep_offline.png` (왼쪽 중앙값, 오른쪽 평균 + bootstrap 95% CI). 2단계 M map(가드 2, step 9 계산)은 60%까지 Mg와 거의 같아 표(`results/sweep/offline_report.json`)에만 있습니다.

폐루프 SR 세트(미리 정한 규칙: 70/80/90%마다 S + Mg·Mx 중 오프라인 중앙값이 낮은 쪽; 40/60%는 3단계 결과 재사용): ['S3', 'Mg_70', 'S2', 'Mx_80', 'S1', 'Mx_90']
조건: closed loop, eager, GPU1 RTX PRO 5000, LIBERO-Spatial tasks 0-9 x init 0-9 + libero_10 tasks 0, 8, 9 x init 0-19 (160 episodes), paired with the stage-3 10-step run (same seed and noise per episode). 10-step 147/160.
최적점 규칙(사용자 결정 12-04): 절감률을 올려 가며 처음으로 [SR 하락 > 5%p 또는 유의하게 낮음(McNemar 양측 p < 0.05)]이 나오면 멈추고, 그 직전 지점.

| 계열 | config | 절감 | SR | 10-step 대비 하락 | base성공→실패 / base실패→성공 | McNemar p | 통과 |
|---|---|---|---|---|---|---|---|
| step reduction | S6 | 40% | 147/160 | +0.0%p | 6 / 6 | 1.000 | 예 |
| step reduction | S4 | 60% | 148/160 | -0.6%p | 6 / 7 | 1.000 | 예 |
| step reduction | S3 | 70% | 151/160 | -2.5%p | 6 / 10 | 0.454 | 예 |
| step reduction | S2 | 80% | 151/160 | -2.5%p | 5 / 9 | 0.424 | 예 |
| step reduction | S1 | 90% | 147/160 | +0.0%p | 9 / 9 | 1.000 | 예 |
| reuse | M_40 | 40% | 154/160 | -4.4%p | 1 / 8 | 0.039 | 예 |
| reuse | M_60 | 60% | 151/160 | -2.5%p | 3 / 7 | 0.344 | 예 |
| reuse | Mg_70 | 70% | 147/160 | +0.0%p | 7 / 7 | 1.000 | 예 |
| reuse | Mx_80 | 80% | 153/160 | -3.8%p | 1 / 7 | 0.070 | 예 |
| reuse | Mx_90 | 90% | 106/160 | +25.6%p | 45 / 4 | 0.000 | 아니오 |

- step reduction 최적점: S1 (90%) — 실패 지점 없음(측정한 최대 절감)
- reuse 최적점: Mx_80 (80%) — 다음 단계에서 실패해 탐색 종료
- 그림: `figs/sweep_sr.png`

## 6단계 2차원 DSE (step 수 N × N-step 안 재사용, 사용자 요청 12-04)
조건: offline, eager, GPU1 RTX PRO 5000 17 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 11 units; comparisons within a unit (same GPU); selection on 140 train calls, reported on 140 test calls; per-call action MSE (50 x 7, normalized) vs the 10-step output with the same noise.
선택 규칙: frontier(target) = lowest train median among configs with total saving in [target, target + 2.5 %).

같은 절감에서 step만 줄인 것과 비교하려면 10% 단위 행을 보면 됩니다(그 사이 목표에서 'step만'은 절감이 더 큰 다음 N입니다).

| 목표 절감 | frontier config | N | N-step 안 재사용 | 실제 절감 | test 중앙값 | step만 (config, 절감, 중앙값) | 재사용만 N=10 (config, 중앙값) | frontier가 둘보다 낮음 | 호출별 승률 vs step만 | 평균 (frontier / step만) | 최악 5% 호출의 오차 비중 (frontier / step만) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10.0% | N10_s100 | 10 | 10% | 10.0% | 3.4e-06 | N9_pure 10%, 1.8e-05 | N10_s100 3.4e-06 | 아니오 | 86% | 2.1e-04 / 1.1e-04 | 96% / 83% |
| 12.5% | N10_s125 | 10 | 13% | 12.6% | 5.0e-06 | N8_pure 20%, 5.5e-05 | N10_s125 5.0e-06 | 아니오 | 92% | 2.8e-04 / 1.5e-04 | 96% / 65% |
| 15.0% | N10_s150 | 10 | 15% | 15.2% | 6.8e-06 | N8_pure 20%, 5.5e-05 | N10_s150 6.8e-06 | 아니오 | 87% | 3.3e-04 / 1.5e-04 | 93% / 65% |
| 17.5% | N10_s175 | 10 | 18% | 17.8% | 1.2e-05 | N8_pure 20%, 5.5e-05 | N10_s175 1.2e-05 | 아니오 | 82% | 4.9e-04 / 1.5e-04 | 92% / 65% |
| 20.0% | N10_s200 | 10 | 20% | 20.1% | 1.5e-05 | N8_pure 20%, 5.5e-05 | N10_s200 1.5e-05 | 아니오 | 79% | 4.5e-04 / 1.5e-04 | 91% / 65% |
| 22.5% | N10_s225 | 10 | 23% | 22.6% | 2.0e-05 | N7_pure 30%, 1.0e-04 | N10_s225 2.0e-05 | 아니오 | 88% | 3.8e-04 / 1.4e-04 | 87% / 30% |
| 25.0% | N10_s250 | 10 | 25% | 25.2% | 2.2e-05 | N7_pure 30%, 1.0e-04 | N10_s250 2.2e-05 | 아니오 | 87% | 4.1e-04 / 1.4e-04 | 88% / 30% |
| 27.5% | N10_s275 | 10 | 28% | 27.5% | 2.5e-05 | N7_pure 30%, 1.0e-04 | N10_s275 2.5e-05 | 아니오 | 86% | 4.7e-04 / 1.4e-04 | 87% / 30% |
| 30.0% | N10_s300 | 10 | 30% | 30.0% | 2.5e-05 | N7_pure 30%, 1.0e-04 | N10_s300 2.5e-05 | 아니오 | 84% | 4.8e-04 / 1.4e-04 | 87% / 30% |
| 32.5% | N10_s325 | 10 | 33% | 32.6% | 2.8e-05 | N6_pure 40%, 2.1e-04 | N10_s325 2.8e-05 | 아니오 | 89% | 6.4e-04 / 2.8e-04 | 84% / 28% |
| 35.0% | N9_s350 | 9 | 28% | 35.1% | 4.9e-05 | N6_pure 40%, 2.1e-04 | N10_s350 4.8e-05 | 아니오 | 87% | 4.5e-04 / 2.8e-04 | 80% / 28% |
| 37.5% | N10_s375 | 10 | 38% | 37.6% | 5.6e-05 | N6_pure 40%, 2.1e-04 | N10_s375 5.6e-05 | 아니오 | 84% | 6.8e-04 / 2.8e-04 | 82% / 28% |
| 40.0% | N9_s400 | 9 | 33% | 40.1% | 5.4e-05 | N6_pure 40%, 2.1e-04 | N10_s400 5.2e-05 | 아니오 | 86% | 5.2e-04 / 2.8e-04 | 81% / 28% |
| 42.5% | N10_s425 | 10 | 43% | 42.5% | 5.4e-05 | N5_pure 50%, 3.6e-04 | N10_s425 5.4e-05 | 아니오 | 92% | 5.3e-04 / 5.7e-04 | 82% / 38% |
| 45.0% | N9_s450 | 9 | 39% | 45.2% | 6.1e-05 | N5_pure 50%, 3.6e-04 | N10_s450 9.7e-05 | 예 | 89% | 6.4e-04 / 5.7e-04 | 81% / 38% |
| 47.5% | N9_s475 | 9 | 42% | 47.7% | 8.3e-05 | N5_pure 50%, 3.6e-04 | N10_s475 1.5e-04 | 예 | 90% | 6.1e-04 / 5.7e-04 | 77% / 38% |
| 50.0% | N9_s500 | 9 | 45% | 50.1% | 1.1e-04 | N5_pure 50%, 3.6e-04 | N10_s500 1.6e-04 | 예 | 90% | 5.9e-04 / 5.7e-04 | 72% / 38% |
| 52.5% | N10_s525 | 10 | 53% | 52.5% | 1.4e-04 | N4_pure 60%, 6.5e-04 | N10_s525 1.4e-04 | 아니오 | 97% | 5.3e-04 / 9.8e-04 | 67% / 31% |
| 55.0% | N9_s550 | 9 | 50% | 55.1% | 2.0e-04 | N4_pure 60%, 6.5e-04 | N10_s550 2.6e-04 | 예 | 91% | 6.7e-04 / 9.8e-04 | 60% / 31% |
| 57.5% | N8_s575 | 8 | 47% | 57.5% | 3.0e-04 | N4_pure 60%, 6.5e-04 | N10_s575 4.1e-04 | 예 | 77% | 1.8e-03 / 9.8e-04 | 56% / 31% |
| 60.0% | N7_s600 | 7 | 43% | 60.2% | 3.3e-04 | N4_pure 60%, 6.5e-04 | N10_s600 4.7e-04 | 예 | 75% | 1.6e-03 / 9.8e-04 | 55% / 31% |
| 62.5% | N10_s625 | 10 | 63% | 62.5% | 3.6e-04 | N3_pure 70%, 1.2e-03 | N10_s625 3.6e-04 | 아니오 | 96% | 1.0e-03 / 1.6e-03 | 53% / 20% |
| 65.0% | N7_s650 | 7 | 50% | 65.1% | 6.7e-04 | N3_pure 70%, 1.2e-03 | N10_s650 6.0e-04 | 아니오 | 76% | 2.1e-03 / 1.6e-03 | 39% / 20% |
| 67.5% | N7_s675 | 7 | 54% | 67.8% | 6.9e-04 | N3_pure 70%, 1.2e-03 | N10_s675 1.5e-03 | 예 | 75% | 2.3e-03 / 1.6e-03 | 43% / 20% |
| 70.0% | N7_s700 | 7 | 58% | 70.3% | 7.5e-04 | N3_pure 70%, 1.2e-03 | N10_s700 3.3e-03 | 예 | 78% | 2.3e-03 / 1.6e-03 | 47% / 20% |
| 72.5% | N4_s725 | 4 | 32% | 72.7% | 1.0e-03 | N2_pure 80%, 2.8e-03 | N10_s725 3.2e-03 | 예 | 91% | 2.4e-03 / 3.6e-03 | 38% / 19% |
| 75.0% | N4_s750 | 4 | 38% | 75.0% | 1.2e-03 | N2_pure 80%, 2.8e-03 | N10_s750 5.8e-03 | 예 | 89% | 2.9e-03 / 3.6e-03 | 36% / 19% |
| 77.5% | N4_s775 | 4 | 44% | 77.7% | 1.5e-03 | N2_pure 80%, 2.8e-03 | N10_s775 1.1e-02 | 예 | 80% | 3.7e-03 / 3.6e-03 | 37% / 19% |
| 80.0% | N2_pure | 2 | 0% | 80.0% | 2.8e-03 | N2_pure 80%, 2.8e-03 | N10_s800 6.4e-03 | 아니오 | - | 3.6e-03 / 3.6e-03 | 19% / 19% |
| 82.5% | N2_s825 | 2 | 13% | 82.5% | 3.3e-03 | N1_pure 90%, 5.8e-03 | N10_s825 9.6e-03 | 예 | 94% | 5.2e-03 / 9.5e-03 | 20% / 25% |
| 85.0% | N2_s850 | 2 | 26% | 85.3% | 5.0e-03 | N1_pure 90%, 5.8e-03 | N10_s850 1.2e-02 | 예 | 71% | 8.1e-03 / 9.5e-03 | 22% / 25% |
| 90.0% | N1_pure | 1 | 0% | 90.0% | 5.8e-03 | N1_pure 90%, 5.8e-03 | -  | 아니오 | - | 9.5e-03 / 9.5e-03 | 25% / 25% |

그림: `figs/dse.png` (왼쪽: 설계 공간, 색 = test 중앙값; 오른쪽: frontier vs step만 vs 재사용만).

## 7단계 추가 비교: 세분화 사다리 + 선택 규칙 ablation (사용자 계획 12-04)
### 세분화 사다리 (A: 선택 규칙 = 민감도÷MAC + DP + 가드로 고정, 결정 단위만 바꿈)
조건: offline, eager, GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 13 units; comparisons within a unit (same GPU) (S9..S2 / M_10..60 / D re-run in every unit); sensitivities P/L: GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 1 units; comparisons within a unit (same GPU); 140 test calls (Spatial 70 + libero_10 70), batch 10, same noise; per-call action MSE (50 x 7, normalized) vs the 10-step output. M = stage-2 maps M_10..60 (same guards: steps 0 and 9 computed, c = 2); win_vs_M = share of calls with lower MSE than M at the same level.
칸 = test 오차 중앙값 (M 대비 call 단위 승률). U/U+는 N = 2, 3, 5가 만드는 절감률에만 있음(U+_N3 = U_N3).

| 절감 | S | M | U | U+ | P | L |
|---|---|---|---|---|---|---|
| 10% | 1.8e-05 (13%) | 3.4e-06 | - | - | 2.1e-06 (70%) | 3.1e-06 (48%) |
| 20% | 5.6e-05 (21%) | 1.5e-05 | - | - | 9.3e-06 (74%) | 1.2e-05 (65%) |
| 30% | 1.0e-04 (15%) | 2.4e-05 | - | - | 1.9e-05 (59%) | 2.6e-05 (51%) |
| 40% | 2.1e-04 (11%) | 5.4e-05 | - | 6.9e-05 (40%) | 6.7e-05 (34%) | 3.9e-05 (69%) |
| 50% | 3.6e-04 (13%) | 1.5e-04 | 1.2e-03 (3%) | - | 1.4e-04 (49%) | 1.3e-04 (78%) |
| 60% | 6.5e-04 (53%) | 6.9e-04 | 6.9e-04 (0%) | 6.9e-04 (0%) | 6.9e-04 (0%) | 6.9e-04 (0%) |
| 70% | 1.2e-03 | - | - | 1.9e-03 | - | - |
| 80% | 2.8e-03 | - | 2.4e-02 | - | - | - |

해석 기준 판정(중앙값 비교):
- 10%: P < S: 예 (2.13e-06 vs 1.83e-05 (P wins 98% of calls)); M < L < P: 아니오 (M / L / P = 3.43e-06 / 3.08e-06 / 2.13e-06)
- 20%: P < S: 예 (9.32e-06 vs 5.58e-05 (P wins 91% of calls)); M < L < P: 아니오 (M / L / P = 1.50e-05 / 1.19e-05 / 9.32e-06)
- 30%: P < S: 예 (1.86e-05 vs 1.05e-04 (P wins 91% of calls)); M < L < P: 아니오 (M / L / P = 2.41e-05 / 2.62e-05 / 1.86e-05)
- 40%: P < S: 예 (6.67e-05 vs 2.10e-04 (P wins 84% of calls)); M < L < P: 아니오 (M / L / P = 5.41e-05 / 3.86e-05 / 6.67e-05)
- 50%: P < S: 예 (1.40e-04 vs 3.65e-04 (P wins 87% of calls)); M < L < P: 아니오 (M / L / P = 1.53e-04 / 1.26e-04 / 1.40e-04)
- 60%: P < S: 아니오 (6.94e-04 vs 6.53e-04 (P wins 47% of calls)); M < L < P: 아니오 (M / L / P = 6.94e-04 / 6.94e-04 / 6.94e-04)
- 요약: P < S 5/6개 수준 → 그대로 기록(일관되지 않음); M < L < P 0/6개 수준 → 그대로 기록(일관되지 않음).
- 그림: `figs/ladder_A.png`. 표 원본: `results/ladder/report_A.json`.

### 선택 규칙 (B: 결정 단위 = (step, 층, 모듈)로 고정)
조건: offline, eager, GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 13 units; comparisons within a unit (same GPU) (S9..S2 / M_10..60 / D re-run in every unit); sensitivities P/L: GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 1 units; comparisons within a unit (same GPU); 140 test calls (Spatial 70 + libero_10 70), batch 10, same noise; per-call action MSE (50 x 7, normalized) vs the 10-step output. M = stage-2 maps M_10..60 (same guards: steps 0 and 9 computed, c = 2); win_vs_M = share of calls with lower MSE than M at the same level.
M-cos = (1 − 인접 step 출력 cosine)÷MAC, M-rule = 민감도 없이 MLP 우선·step 9와 MLP L0–L1 제외·MAC 큰 순(동률은 앞 step, 낮은 층), M-attn/M-mlp = 한 모듈 종류만. 가드는 모두 같음.

| 절감 | S | M | M-cos | M-rule | M-attn | M-mlp | D |
|---|---|---|---|---|---|---|---|
| 10% | 1.8e-05 (13%) | 3.4e-06 | 5.6e-05 (1%) | 2.2e-06 (74%) | 3.8e-06 (42%) | 3.4e-06 (0%) | 7.1e-06 (26%) |
| 20% | 5.6e-05 (21%) | 1.5e-05 | 7.1e-05 (7%) | 8.1e-06 (79%) | 7.8e-05 (11%) | 1.5e-05 (0%) | 3.0e-05 (33%) |
| 30% | 1.0e-04 (15%) | 2.4e-05 | 1.5e-04 (3%) | 1.6e-04 (6%) | - | 9.9e-05 (6%) | 7.8e-05 (12%) |
| 40% | 2.1e-04 (11%) | 5.4e-05 | 2.8e-04 (4%) | 2.3e-04 (5%) | - | - | 2.6e-04 (4%) |
| 50% | 3.6e-04 (13%) | 1.5e-04 | 1.7e-03 (2%) | 3.5e-04 (6%) | - | - | 5.4e-04 (4%) |
| 60% | 6.5e-04 (53%) | 6.9e-04 | 6.9e-04 (0%) | - | - | - | 6.9e-04 (0%) |

324칸(step 1–9 × 18층 × 2모듈, train 20 calls 평균) Spearman: (1-cos, sens) ρ = 0.319, (rel_in_mod, sens) ρ = 0.295, (rel_in_mod, rel_out) ρ = 0.760.
마지막 값 ≥ 0.6 → online δ(D) 포함. D는 2단계 실행(같은 test calls·noise)을 재사용하고, 수준마다 train 절감률이 가장 가까운 δ를 골랐습니다: D_10 = D_0.07924 (train 8.1%, test 8.0%), D_20 = D_0.1077 (train 17.4%, test 17.2%), D_30 = D_0.1464 (train 30.6%, test 30.3%), D_40 = D_0.1991 (train 44.5%, test 44.7%), D_50 = D_0.2706 (train 51.6%, test 51.5%), D_60 = D_0.5 (train 59.6%, test 59.6%).
- 그림: `figs/ladder_B.png`. 표 원본: `results/ladder/report_B.json`.

### 성공률 재확인 (C)
선택: per level (40 %, 60 %): the 2 configs of A+B with the lowest test median MSE (identical outputs counted once) + P; a config with the same per-call test outputs as an already evaluated map reuses that closed-loop run → ['L_40', 'P_40', 'U_N3', 'P_60']
이미 폐루프로 잰 맵과 test 출력이 같아 다시 돌리지 않음(그 결과를 씀): U_N3 = M_60, P_60 = M_60
조건: closed loop, eager, GPU per run in 'gpu' (1 = RTX PRO 5000; 0 = RTX PRO 6000 Max-Q shared with other users' jobs, 10 GiB allocator cap; see gpu_check_base10_gpu0), 160 episodes (Spatial 10 tasks x init 0-9 + libero_10 tasks 0/8/9 x init 0-19), paired with the stage-3 10-step run (same seed and noise per episode); two-sided exact McNemar; Holm over every comparison listed (15). 10-step 147/160.

| config | 단계 | GPU | 명목 절감 | 성공 | 10-step 대비 | base성공→실패 / base실패→성공 | McNemar p | Holm p | 통과(원 p) | 통과(Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| M_40 | stage 3 | 1 | 40% | 154/160 | +4.4%p | 1 / 8 | 0.0391 | 0.547 | 예 | 예 |
| M_60 | stage 3 | 1 | 60% | 151/160 | +2.5%p | 3 / 7 | 0.344 | 1 | 예 | 예 |
| S4 | stage 3 | 1 | 60% | 148/160 | +0.6%p | 6 / 7 | 1 | 1 | 예 | 예 |
| S6 | stage 3 | 1 | 40% | 147/160 | -0.0%p | 6 / 6 | 1 | 1 | 예 | 예 |
| U_r4 | stage 3 | 1 | 40% | 151/160 | +2.5%p | 5 / 9 | 0.424 | 1 | 예 | 예 |
| Mg_70 | stage 5 | 1 | 70% | 147/160 | -0.0%p | 7 / 7 | 1 | 1 | 예 | 예 |
| Mx_80 | stage 5 | 1 | 80% | 153/160 | +3.8%p | 1 / 7 | 0.0703 | 0.914 | 예 | 예 |
| Mx_90 | stage 5 | 1 | 89% | 106/160 | -25.6%p | 45 / 4 | 8.23e-10 | 1.23e-08 | 아니오 | 아니오 |
| S1 | stage 5 | 1 | 90% | 147/160 | -0.0%p | 9 / 9 | 1 | 1 | 예 | 예 |
| S2 | stage 5 | 1 | 80% | 151/160 | +2.5%p | 5 / 9 | 0.424 | 1 | 예 | 예 |
| S3 | stage 5 | 1 | 70% | 151/160 | +2.5%p | 6 / 10 | 0.454 | 1 | 예 | 예 |
| L_40 | stage 7 | 1 | 40% | 151/160 | +2.5%p | 3 / 7 | 0.344 | 1 | 예 | 예 |
| P_40 | stage 7 | 0 | 40% | 151/160 | +2.5%p | 4 / 8 | 0.388 | 1 | 예 | 예 |
| N7_s600 | stage 6 DSE | 1 | 60% | 153/160 | +3.8%p | 2 / 8 | 0.109 | 1 | 예 | 예 |
| N7_s700 | stage 6 DSE | 0 | 70% | 152/160 | +3.1%p | 2 / 7 | 0.18 | 1 | 예 | 예 |

P_40 (GPU0) 같은 GPU의 10-step과 짝지은 비교 (Holm 제외): 151/160 vs 150/160, base성공→실패 3 / base실패→성공 4, McNemar p 1.

N7_s700 (GPU0) 같은 GPU의 10-step과 짝지은 비교 (Holm 제외): 152/160 vs 150/160, base성공→실패 4 / base실패→성공 6, McNemar p 0.754.

GPU 확인 (Holm 제외): 10-step을 GPU0(다른 사용자 작업과 공유)에서 다시 돌림 → 150/160 (GPU1 147/160), 같은 결과 149/160 episode, GPU1성공→GPU0실패 4 / 반대 7, McNemar p 0.549. GPU0에서 돈 config의 10-step 대비 차이는 이 GPU 차이를 포함합니다.

### Thor (D)
`thor/maps/P_40.json`, `P_60.json`을 `thor_list.txt`에 추가했습니다. `run_all.sh` 기본값은 모든 config(10-step 기준선 포함)에 adaRMS 상수화(const_time)를 켜고 잽니다.

## 8단계: M vs P 재판정, 원인 진단, 개선 1회, 꼬리 분석 (사용자 계획 12-04 23:40)

판정 규칙은 숫자를 보기 전에 정했습니다(`stage8.py` 머리말). 모두 offline, eager, 고정 noise.

### 2. M vs P 재판정
조건: offline, eager, fixed noise; train20 = the 20 Q3 train calls the sensitivities were measured on (units s8tr: GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 2 units; comparisons within a unit (same GPU)); test = 140 test calls (ladderA units: GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 13 units; comparisons within a unit (same GPU); s8te: GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 14 units; comparisons within a unit (same GPU)); bootstrap: 10000 paired resamples of calls, seed 0

| 절감 | config | train20 평균 | train20 중앙값 | train20 최악 1 call 비중 | 단일 칸 민감도 합(예측) | test 평균 | test 중앙값 | test p90 |
|---|---|---|---|---|---|---|---|---|
| 10% | S9 | 1.70e-05 | 1.71e-05 | 8% | - | 1.07e-04 | 1.83e-05 | 3.50e-05 |
| 10% | M_10 | 4.81e-06 | 2.14e-06 | 43% | 3.50e-05 | 2.11e-04 | 3.43e-06 | 4.27e-05 |
| 10% | P_10 | 3.00e-06 | 2.11e-06 | 28% | 4.29e-05 | 1.84e-05 | 2.13e-06 | 8.63e-06 |
| 10% | L_10 | 9.54e-06 | 2.31e-06 | 63% | 4.36e-05 | 1.93e-05 | 3.08e-06 | 2.91e-05 |
| 20% | S8 | 4.95e-05 | 4.63e-05 | 8% | - | 1.49e-04 | 5.58e-05 | 8.63e-05 |
| 20% | M_20 | 4.71e-05 | 8.99e-06 | 71% | 7.44e-05 | 4.47e-04 | 1.50e-05 | 1.94e-04 |
| 20% | P_20 | 2.40e-05 | 9.66e-06 | 54% | 8.78e-05 | 3.03e-04 | 9.32e-06 | 7.37e-05 |
| 20% | L_20 | 1.20e-03 | 5.32e-06 | 50% | 8.75e-05 | 4.59e-04 | 1.19e-05 | 2.13e-04 |
| 30% | S7 | 9.69e-05 | 8.46e-05 | 9% | - | 1.41e-04 | 1.05e-04 | 1.73e-04 |
| 30% | M_30 | 6.72e-04 | 1.62e-05 | 91% | 1.23e-04 | 4.81e-04 | 2.41e-05 | 2.59e-04 |
| 30% | P_30 | 4.32e-05 | 1.63e-05 | 56% | 1.39e-04 | 3.44e-04 | 1.86e-05 | 1.42e-04 |
| 30% | L_30 | 6.80e-04 | 1.53e-05 | 91% | 1.34e-04 | 6.90e-04 | 2.62e-05 | 2.82e-04 |
| 40% | S6 | 1.96e-04 | 1.82e-04 | 9% | - | 2.77e-04 | 2.10e-04 | 3.42e-04 |
| 40% | M_40 | 1.26e-03 | 3.17e-05 | 48% | 1.78e-04 | 5.20e-04 | 5.41e-05 | 3.31e-04 |
| 40% | P_40 | 7.17e-04 | 6.67e-05 | 84% | 2.00e-04 | 4.47e-04 | 6.67e-05 | 4.15e-04 |
| 40% | L_40 | 1.25e-03 | 2.31e-05 | 50% | 1.91e-04 | 4.43e-04 | 3.86e-05 | 2.18e-04 |
| 50% | S5 | 5.58e-04 | 3.02e-04 | 42% | - | 5.67e-04 | 3.65e-04 | 6.55e-04 |
| 50% | M_50 | 7.33e-04 | 1.34e-04 | 72% | 2.57e-04 | 5.83e-04 | 1.53e-04 | 5.44e-04 |
| 50% | P_50 | 7.36e-04 | 1.31e-04 | 75% | 3.34e-04 | 4.92e-04 | 1.40e-04 | 4.99e-04 |
| 50% | L_50 | 7.10e-04 | 7.36e-05 | 54% | 2.80e-04 | 5.38e-04 | 1.26e-04 | 5.51e-04 |

| 절감 | P가 M보다 오차 작은 test call 비율 [95% CI] | 중앙값 차이 M−P [95% CI] | train20 평균 M / P | 예측 합 M / P | 판정 |
|---|---|---|---|---|---|
| 10% | 70% [62, 78] | +1.30e-06 [+6.27e-07, +1.89e-06] | 4.81e-06 / 3.00e-06 | 3.50e-05 / 4.29e-05 | 탐색 실패 |
| 20% | 74% [66, 81] | +5.65e-06 [+1.99e-06, +1.38e-05] | 4.71e-05 / 2.40e-05 | 7.44e-05 / 8.78e-05 | 탐색 실패 |
| 30% | 59% [51, 67] | +5.47e-06 [+1.22e-06, +1.35e-05] | 6.72e-04 / 4.32e-05 | 1.23e-04 / 1.39e-04 | 탐색 실패 |
| 40% | 34% [26, 41] | -1.26e-05 [-2.79e-05, -1.85e-06] | 1.26e-03 / 7.17e-04 | 1.78e-04 / 2.00e-04 | 탐색 실패 |
| 50% | 49% [41, 58] | +1.32e-05 [-7.04e-06, +3.77e-05] | 7.33e-04 / 7.36e-04 | 2.57e-04 / 3.34e-04 | 과적합/지표 불일치 |

- 규칙: train20(민감도를 잰 바로 그 20 call) 평균에서도 M이 P보다 나쁘면 '탐색 실패', 아니면 '과적합/지표 불일치'.
- 주의: train20 평균은 최악 1 call이 전체의 절반 이상을 차지하는 경우가 많습니다(위 표). 중앙값으로는 10–30%에서 M과 P가 거의 같습니다.

### 3. 원인 진단: 연속 재사용 금지(c = 1)

| map | c | 칸 수 | 절감 | 연속 2번째 칸 | 예측(단일 칸 합) | train20 실제 | 실제/예측 (train20) | test140 실제 | 실제/예측 (test140) |
|---|---|---|---|---|---|---|---|---|---|
| M1_10 | 1 | 31 | 10.0% | 0 | 3.53e-05 | 4.63e-06 | 0.13 | 1.16e-04 | 3.28 |
| M_10 | 2 | 31 | 10.0% | 7 | 3.50e-05 | 4.81e-06 | 0.14 | 1.35e-04 | 3.85 |
| M1_20 | 1 | 66 | 20.0% | 0 | 7.91e-05 | 6.17e-04 | 7.79 | 2.55e-04 | 3.22 |
| M_20 | 2 | 62 | 20.1% | 27 | 7.44e-05 | 4.71e-05 | 0.63 | 4.46e-04 | 6.00 |
| M1_30 | 1 | 107 | 30.2% | 0 | 1.35e-04 | 6.40e-04 | 4.73 | 3.78e-04 | 2.80 |
| M_30 | 2 | 101 | 30.0% | 40 | 1.23e-04 | 6.72e-04 | 5.48 | 4.81e-04 | 3.92 |
| M1_40 | 1 | 144 | 39.7% | 0 | 2.84e-04 | 6.36e-04 | 2.24 | 4.82e-04 | 1.70 |
| M_40 | 2 | 142 | 40.1% | 64 | 1.78e-04 | 1.26e-03 | 7.08 | 4.99e-04 | 2.80 |

결정: c = 1 맵 4개의 train20 비율 중앙값 3.48 → > 2 → 개선안 2(조건부 greedy). (median over M1_10..M1_40 of actual/predicted on the 20 train calls <= 2 -> improvement 1 (two-step-run cost), else improvement 2 (conditional greedy); fixed before the diag numbers were seen)

### 3b. 개선 1회: 개선안 2 (조건부 greedy, train20 평균 목표)
greedy 진행(train20): 5% 2.50e-06, 10% 2.71e-06, 15% 9.96e-06, 20% 6.39e-04, 25% 6.14e-04, 30% 1.09e-03, 35% 4.20e-04, 40% 3.27e-04, 45% 6.63e-04, 50% 1.27e-03
test 140 calls, 1회 평가 (GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 14 units; comparisons within a unit (same GPU)).

| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | I2가 이 config보다 오차 작은 call 비율 |
|---|---|---|---|---|---|---|
| 10% | I2_10 | 2.92e-06 | 2.45e-05 | 3.72e-05 | 71% |  |
| 10% | M_10 | 3.31e-06 | 1.35e-04 | 4.27e-05 | 94% | 57% |
| 10% | P_10 | 2.13e-06 | 1.84e-05 | 8.63e-06 | 84% | 34% |
| 10% | L_10 | 2.98e-06 | 1.92e-05 | 2.91e-05 | 64% | 54% |
| 10% | S9 | 1.83e-05 | 1.65e-04 | 3.50e-05 | 89% | 91% |
| 20% | I2_20 | 1.36e-05 | 3.92e-04 | 2.24e-04 | 90% |  |
| 20% | M_20 | 1.50e-05 | 4.46e-04 | 1.95e-04 | 91% | 62% |
| 20% | P_20 | 9.32e-06 | 3.03e-04 | 6.47e-05 | 94% | 43% |
| 20% | L_20 | 1.23e-05 | 4.58e-04 | 2.13e-04 | 91% | 51% |
| 20% | S8 | 5.58e-05 | 1.50e-04 | 8.63e-05 | 65% | 81% |
| 30% | I2_30 | 5.19e-04 | 1.33e-03 | 1.85e-03 | 53% |  |
| 30% | M_30 | 2.44e-05 | 4.81e-04 | 2.62e-04 | 87% | 3% |
| 30% | P_30 | 1.86e-05 | 3.45e-04 | 1.42e-04 | 90% | 3% |
| 30% | L_30 | 2.62e-05 | 6.89e-04 | 2.82e-04 | 90% | 4% |
| 30% | S7 | 1.06e-04 | 1.41e-04 | 1.73e-04 | 29% | 0% |
| 40% | I2_40 | 2.61e-04 | 1.13e-03 | 1.55e-03 | 58% |  |
| 40% | M_40 | 5.44e-05 | 4.99e-04 | 3.18e-04 | 82% | 2% |
| 40% | P_40 | 6.67e-05 | 4.67e-04 | 4.15e-04 | 77% | 5% |
| 40% | L_40 | 3.96e-05 | 4.43e-04 | 2.18e-04 | 85% | 3% |
| 40% | S6 | 2.10e-04 | 2.77e-04 | 3.42e-04 | 27% | 41% |
| 50% | I2_50 | 7.97e-04 | 1.92e-03 | 3.08e-03 | 40% |  |
| 50% | M_50 | 1.53e-04 | 5.84e-04 | 5.44e-04 | 67% | 1% |
| 50% | P_50 | 1.40e-04 | 4.94e-04 | 4.99e-04 | 61% | 1% |
| 50% | L_50 | 1.26e-04 | 5.38e-04 | 5.51e-04 | 69% | 1% |
| 50% | S5 | 3.65e-04 | 5.64e-04 | 6.55e-04 | 37% | 6% |

### 4. 꼬리 분석: 오차 상위 5% call (7/140)
조건: test 140 calls, ladderA units (GPU1 RTX PRO 5000 1 units + GPU0 RTX PRO 6000 Max-Q (shared with other users' jobs, 10 GiB allocator cap) 13 units; comparisons within a unit (same GPU)); top 5 % = 7 calls per config; gripper = sign of the reference chunk's gripper action (dim 6; > 0 close), flip = sign change inside the first 10 (executed) / all 50 actions; state_gripper_qpos = observation.state[6:8] after the pre-processor

40% Jaccard:

| | S6 | U+_N2 | P_40 | L_40 | M_40 |
|---|---|---|---|---|---|
| S6 | 1 | 0.40 | 0.56 | 0.75 | 0.40 |
| U+_N2 | 0.40 | 1 | 0.56 | 0.27 | 0.40 |
| P_40 | 0.56 | 0.56 | 1 | 0.56 | 0.56 |
| L_40 | 0.75 | 0.27 | 0.56 | 1 | 0.56 |
| M_40 | 0.40 | 0.40 | 0.56 | 0.56 | 1 |

40% 꼬리 call (12개, 어느 config의 상위 5%에 드는지):

| call | episode 성공 | env step / 길이 | 위치 | gripper 명령 | 실행 10 action 안 전환 | 50 action 안 전환 | 상위 5%인 config |
|---|---|---|---|---|---|---|---|
| libero_10_t8_i4_c18 | 성공 | 180 / 389 | 46% | close | 아니오 | 예 | S6, U+_N2, P_40, L_40, M_40 |
| libero_spatial_t0_i1_c2 | 성공 | 20 / 75 | 27% | open | 아니오 | 예 | S6, U+_N2, P_40, L_40, M_40 |
| libero_spatial_t2_i0_c7 | 성공 | 70 / 99 | 71% | close | 아니오 | 예 | S6, U+_N2, P_40, L_40, M_40 |
| libero_10_t9_i0_c19 | 성공 | 190 / 242 | 79% | open | 아니오 | 아니오 | S6, P_40, L_40, M_40 |
| libero_spatial_t2_i1_c6 | 성공 | 60 / 97 | 62% | close | 아니오 | 예 | U+_N2, P_40, M_40 |
| libero_spatial_t5_i1_c4 | 성공 | 40 / 85 | 47% | close | 아니오 | 아니오 | S6, P_40, L_40 |
| libero_10_t8_i3_c38 | 실패 | 380 / 520 | 73% | open | 아니오 | 예 | S6, U+_N2 |
| libero_10_t9_i3_c0 | 성공 | 0 / 240 | 0% | open | 아니오 | 아니오 | U+_N2, P_40 |
| libero_spatial_t2_i0_c9 | 성공 | 90 / 99 | 91% | close | 아니오 | 예 | L_40, M_40 |
| libero_spatial_t5_i1_c3 | 성공 | 30 / 85 | 35% | close | 아니오 | 아니오 | S6, L_40 |
| libero_10_t9_i3_c15 | 성공 | 150 / 240 | 62% | close | 예 | 예 | M_40 |
| libero_spatial_t8_i1_c4 | 성공 | 40 / 93 | 43% | open | 아니오 | 예 | U+_N2 |

꼬리 vs test 전체: 실행 10 action 안 gripper 전환 8% vs 10%, 50 action 안 67% vs 59%, close 명령 58% vs 44%, episode 내 위치 중앙값 54% vs 50%, libero_10 비율 42% vs 50%.

50% Jaccard:

| | S5 | U_N2 | P_50 | L_50 | M_50 |
|---|---|---|---|---|---|
| S5 | 1 | 0.75 | 0.40 | 0.40 | 0.27 |
| U_N2 | 0.75 | 1 | 0.27 | 0.27 | 0.27 |
| P_50 | 0.40 | 0.27 | 1 | 0.56 | 0.40 |
| L_50 | 0.40 | 0.27 | 0.56 | 1 | 0.75 |
| M_50 | 0.27 | 0.27 | 0.40 | 0.75 | 1 |

50% 꼬리 call (14개, 어느 config의 상위 5%에 드는지):

| call | episode 성공 | env step / 길이 | 위치 | gripper 명령 | 실행 10 action 안 전환 | 50 action 안 전환 | 상위 5%인 config |
|---|---|---|---|---|---|---|---|
| libero_10_t8_i4_c18 | 성공 | 180 / 389 | 46% | close | 아니오 | 예 | S5, U_N2, P_50, L_50, M_50 |
| libero_spatial_t0_i1_c2 | 성공 | 20 / 75 | 27% | open | 아니오 | 예 | S5, U_N2, P_50, L_50, M_50 |
| libero_spatial_t2_i0_c7 | 성공 | 70 / 99 | 71% | close | 아니오 | 예 | S5, U_N2, P_50, L_50, M_50 |
| libero_10_t9_i0_c19 | 성공 | 190 / 242 | 79% | open | 아니오 | 아니오 | P_50, L_50, M_50 |
| libero_spatial_t5_i1_c4 | 성공 | 40 / 85 | 47% | close | 아니오 | 아니오 | S5, P_50, L_50 |
| libero_10_t8_i3_c38 | 실패 | 380 / 520 | 73% | open | 아니오 | 예 | S5, U_N2 |
| libero_spatial_t2_i0_c9 | 성공 | 90 / 99 | 91% | close | 아니오 | 예 | L_50, M_50 |
| libero_spatial_t2_i1_c6 | 성공 | 60 / 97 | 62% | close | 아니오 | 예 | S5, U_N2 |
| libero_spatial_t5_i1_c3 | 성공 | 30 / 85 | 35% | close | 아니오 | 아니오 | L_50, M_50 |
| libero_spatial_t8_i1_c4 | 성공 | 40 / 93 | 43% | open | 아니오 | 예 | S5, U_N2 |
| libero_10_t8_i2_c51 | 실패 | 510 / 520 | 98% | open | 아니오 | 아니오 | M_50 |
| libero_10_t9_i2_c0 | 성공 | 0 / 235 | 0% | open | 아니오 | 아니오 | P_50 |
| libero_10_t9_i3_c0 | 성공 | 0 / 240 | 0% | open | 아니오 | 아니오 | P_50 |
| libero_10_t9_i3_c18 | 성공 | 180 / 240 | 75% | open | 아니오 | 아니오 | U_N2 |

꼬리 vs test 전체: 실행 10 action 안 gripper 전환 0% vs 10%, 50 action 안 50% vs 59%, close 명령 43% vs 44%, episode 내 위치 중앙값 54% vs 50%, libero_10 비율 50% vs 50%.

### 5. 꼬리 목표 맵 (test 미사용 pool에서 선택)
pool: 10-step 새 rollout 16 episode (libero_spatial task 0-9 init 2, libero_10 task 0/8/9 init 5-6; offline split의 episode와 겹치지 않음), call {'libero_spatial': 110, 'libero_10': 203} 중 suite별 70개 = 140 call. 점수 = 칸별 단일 칸 민감도의 상위 10% call(14개) 평균, M과 같은 DP·guard(c = 2).
test 140 calls, 1회 평가 (GPU1 RTX PRO 5000 14 units; comparisons within a unit (same GPU)).

| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | T가 이 config보다 오차 작은 call 비율 |
|---|---|---|---|---|---|---|
| 10% | T_10 | 1.63e-04 | 3.06e-04 | 4.37e-04 | 42% |  |
| 10% | M_10 | 3.54e-06 | 2.17e-04 | 4.02e-05 | 96% | 3% |
| 10% | P_10 | 2.27e-06 | 1.56e-05 | 9.70e-06 | 81% | 1% |
| 10% | L_10 | 3.21e-06 | 2.19e-05 | 2.88e-05 | 69% | 1% |
| 10% | S9 | 1.84e-05 | 1.13e-04 | 3.49e-05 | 83% | 1% |
| 20% | T_20 | 5.20e-04 | 7.80e-04 | 1.20e-03 | 30% |  |
| 20% | M_20 | 1.45e-05 | 4.42e-04 | 1.95e-04 | 91% | 4% |
| 20% | P_20 | 9.38e-06 | 2.27e-04 | 6.98e-05 | 92% | 2% |
| 20% | L_20 | 1.19e-05 | 4.74e-04 | 2.15e-04 | 92% | 4% |
| 20% | S8 | 5.53e-05 | 1.50e-04 | 8.34e-05 | 65% | 1% |
| 30% | T_30 | 2.51e-04 | 6.15e-04 | 1.03e-03 | 49% |  |
| 30% | M_30 | 2.29e-05 | 4.77e-04 | 2.61e-04 | 87% | 6% |
| 30% | P_30 | 1.89e-05 | 3.39e-04 | 1.35e-04 | 90% | 3% |
| 30% | L_30 | 2.55e-05 | 6.86e-04 | 2.76e-04 | 90% | 7% |
| 30% | S7 | 1.04e-04 | 1.40e-04 | 1.74e-04 | 29% | 7% |
| 40% | T_40 | 8.60e-04 | 1.46e-03 | 2.72e-03 | 31% |  |
| 40% | M_40 | 5.09e-05 | 5.16e-04 | 3.32e-04 | 82% | 3% |
| 40% | P_40 | 6.84e-05 | 4.41e-04 | 4.07e-04 | 75% | 2% |
| 40% | L_40 | 3.90e-05 | 4.35e-04 | 2.17e-04 | 85% | 3% |
| 40% | S6 | 2.09e-04 | 2.82e-04 | 3.42e-04 | 29% | 0% |
| 50% | T_50 | 1.29e-03 | 2.34e-03 | 5.46e-03 | 26% |  |
| 50% | M_50 | 1.54e-04 | 5.73e-04 | 5.49e-04 | 66% | 3% |
| 50% | P_50 | 1.41e-04 | 4.85e-04 | 5.05e-04 | 61% | 2% |
| 50% | L_50 | 1.26e-04 | 5.33e-04 | 5.51e-04 | 69% | 3% |
| 50% | S5 | 3.67e-04 | 5.56e-04 | 6.43e-04 | 36% | 1% |

진단 (pool만 사용, test 미사용): pool 측정 자체는 기존 train 20 call과 맞습니다(칸별 중앙값 Spearman 0.86, call별 중앙값 민감도 1.33e-06 vs 1.32e-06). 그런데 call 하나(libero_10_t8_i5_c29)는 어느 칸을 재사용해도 오차가 크고(중앙값 9.06e-03, 보통 call의 6833배), 칸 97%의 상위 14 call에 들어갑니다. 그래서 꼬리 점수는 그 call을 덜 흔드는 칸을 고르게 됐고, 보통 call 기준 민감도와는 반대로 갔습니다(꼬리 점수 vs pool 칸별 중앙값 Spearman -0.28).

### 6. 누락 보고
- B의 Spearman (324칸, k = 1..9): (1−cos, 민감도) 0.319, (모듈 입력 변화량, 민감도) 0.295, (모듈 입력 변화량, 출력 변화량) 0.760.
- online δ 조건(마지막 값 ≥ 0.6): 0.760 → 통과, D_10..D_60을 평가함(δ는 train에서 수준별 선택).
- Holm 보정 p (10-step과 짝지은 McNemar, 비교 15개): M_40 0.547, M_60 1, S4 1, S6 1, U_r4 1, Mg_70 1, Mx_80 0.914, Mx_90 1.23e-08, S1 1, S2 1, S3 1, L_40 1, P_40 1, N7_s600 1, N7_s700 1.
- 파싱 버그 영향: `ladder.py srreport`의 jsonl 읽기 함수가 이미 dict로 바뀐 줄에 `.strip()`을 불러 집계 전체가 예외로 멈췄습니다(23:10). 잘못된 숫자를 만든 것이 아니라 숫자를 하나도 만들지 못한 것이고, episode 기록(episodes.jsonl)은 건드리지 않습니다. 이전 성공률(3·5단계)은 `sweep.py`의 다른 읽기 함수로 집계했고, 고친 뒤 다시 집계한 값과 10개 config 모두 성공 수·불일치 쌍이 같습니다.

## 9단계 중앙값 목표 · 정확한 greedy · M-BU (사용자 계획 12-05, 수정본 17:20; 이 라운드 후 발표용으로 동결)

선택에는 test 140 call을 쓰지 않았습니다(8단계 pool만 사용). 규칙은 `stage9.py`·`stage9b.py` 머리말에 해당 수치를 보기 전에 적어 두었습니다. GPU 정책(12-05 17:25): 두 GPU 모두 같은 유휴 판정(사용률 ≤ 10%, 여유 메모리 ≥ 10 GB, 자기 프로세스 포함; 계획의 16 GB를 사용자 요청으로 완화)을 통과할 때만 사용.

### 0. 중앙값 목표 맵 (MD) — 추가 실행 없음
점수 = 8단계 pool 140 call(test와 episode가 겹치지 않음)에서 이미 잰 칸별 단일 칸 민감도의 **중앙값**. M과 같은 점수/MAC DP·guard. 새 선택 측정 없음.

test 140 calls, 1회 평가 (GPU1 RTX PRO 5000 14 units; comparisons within a unit (same GPU), eager).

| 절감 | config | 중앙값 | 평균 | p90 | 최악 5% 비중 | MD가 이 config보다 오차 작은 call 비율 | 중앙값 차 (MD − 이 config) [95% CI] |
|---|---|---|---|---|---|---|---|
| 10% | MD_10 | 3.18e-06 | 1.68e-04 | 5.40e-05 | 95% |  |  |
| 10% | M_10 | 3.54e-06 | 2.17e-04 | 4.02e-05 | 96% | 50% | -3.6e-07 [-8.5e-07, +2.4e-07] |
| 10% | P_10 | 2.27e-06 | 1.56e-05 | 9.70e-06 | 81% | 27% | +9.1e-07 [+5.4e-07, +1.5e-06] |
| 10% | L_10 | 3.21e-06 | 2.19e-05 | 2.88e-05 | 69% | 49% | -3.1e-08 [-5.5e-07, +4.6e-07] |
| 10% | S9 | 1.84e-05 | 1.13e-04 | 3.49e-05 | 83% | 88% | -1.5e-05 [-1.7e-05, -1.5e-05] |
| 20% | MD_20 | 1.12e-05 | 3.41e-04 | 1.30e-04 | 92% |  |  |
| 20% | M_20 | 1.45e-05 | 4.42e-04 | 1.95e-04 | 91% | 71% | -3.3e-06 [-1.0e-05, -6.0e-07] |
| 20% | P_20 | 9.38e-06 | 2.27e-04 | 6.98e-05 | 92% | 46% | +1.8e-06 [-2.4e-07, +4.0e-06] |
| 20% | L_20 | 1.19e-05 | 4.74e-04 | 2.15e-04 | 92% | 51% | -7.0e-07 [-4.8e-06, +3.0e-06] |
| 20% | S8 | 5.53e-05 | 1.50e-04 | 8.34e-05 | 65% | 84% | -4.4e-05 [-4.9e-05, -3.8e-05] |
| 30% | MD_30 | 3.00e-05 | 6.19e-04 | 3.49e-04 | 86% |  |  |
| 30% | M_30 | 2.29e-05 | 4.77e-04 | 2.61e-04 | 87% | 30% | +7.1e-06 [+2.1e-06, +1.5e-05] |
| 30% | P_30 | 1.89e-05 | 3.39e-04 | 1.35e-04 | 90% | 31% | +1.1e-05 [+6.6e-06, +2.3e-05] |
| 30% | L_30 | 2.55e-05 | 6.86e-04 | 2.76e-04 | 90% | 34% | +4.5e-06 [-2.8e-06, +1.2e-05] |
| 30% | S7 | 1.04e-04 | 1.40e-04 | 1.74e-04 | 29% | 81% | -7.4e-05 [-8.1e-05, -6.2e-05] |
| 40% | MD_40 | 6.18e-05 | 1.02e-03 | 1.50e-03 | 68% |  |  |
| 40% | M_40 | 5.09e-05 | 5.16e-04 | 3.32e-04 | 82% | 50% | +1.1e-05 [-1.1e-05, +3.0e-05] |
| 40% | P_40 | 6.84e-05 | 4.41e-04 | 4.07e-04 | 75% | 56% | -6.6e-06 [-3.0e-05, +1.6e-05] |
| 40% | L_40 | 3.90e-05 | 4.35e-04 | 2.17e-04 | 85% | 39% | +2.3e-05 [+2.2e-06, +4.5e-05] |
| 40% | S6 | 2.09e-04 | 2.82e-04 | 3.42e-04 | 29% | 77% | -1.5e-04 [-1.7e-04, -1.2e-04] |
| 50% | MD_50 | 1.42e-04 | 5.35e-04 | 4.70e-04 | 68% |  |  |
| 50% | M_50 | 1.54e-04 | 5.73e-04 | 5.49e-04 | 66% | 76% | -1.2e-05 [-3.0e-05, -4.4e-06] |
| 50% | P_50 | 1.41e-04 | 4.85e-04 | 5.05e-04 | 61% | 61% | +9.2e-07 [-2.3e-05, +2.3e-05] |
| 50% | L_50 | 1.26e-04 | 5.33e-04 | 5.51e-04 | 69% | 39% | +1.6e-05 [-7.6e-06, +2.5e-05] |
| 50% | S5 | 3.67e-04 | 5.56e-04 | 6.43e-04 | 36% | 91% | -2.3e-04 [-2.6e-04, -1.9e-04] |

**꼬리 표시 (40%)**: MD_40은 중앙값이 M_40과 비슷하지만(CI가 0 포함) 평균 1.98배, p90 4.5배로 꼬리가 커졌습니다. 중앙값만 목표로 하면 꼬리를 보지 않는다는 점이 드러난 구간입니다.

### A. GPU 일치 확인
(대기 중)

### 1. 정확한 greedy (G, 목표 = pool 40 call 오차 중앙값)
선택 call: pool 140 중 suite별 앞 20개 = 40 call. 매 round 가능한 칸 전부를 실제로 돌려(현재 맵 + 그 칸) 오차 중앙값 증가/절감이 가장 작은 칸 1개를 추가. round 7회 (진행 중), 계산 시간 합 0.2 h (GPU1, eager). 증분 실행 확인: 전체 실행과 비트 동일.
(test 평가 대기 중)

### 2. M-BU (BAC의 Bubbling Union 적용)
ℓ(layer, module) = pool 140 call × step 1–8 단일 칸 민감도의 중앙값; U = 상위 n개. M의 DP에 '어떤 layer l′의 MLP를 계산하는 step에서는 U 중 layer < l′인 칸도 계산' 제약을 넣고 λ를 다시 맞춰 절감 목표를 유지(U가 비면 M과 같음을 확인).
- n = 3: U = L1-mlp, L0-mlp, L17-mlp; M과 다른 칸 수(M-BU에만 / M에만) 10% 0/0, 20% 1/1, 30% 2/1, 40% 3/2, 50% 0/0
- n = 5: U = L1-mlp, L0-mlp, L17-mlp, L2-mlp, L17-attn; M과 다른 칸 수(M-BU에만 / M에만) 10% 0/0, 20% 3/3, 30% 5/3, 40% 5/4, 50% 0/0
- n = 9: U = L1-mlp, L0-mlp, L17-mlp, L2-mlp, L17-attn, L7-attn, L14-attn, L16-mlp, L13-mlp; M과 다른 칸 수(M-BU에만 / M에만) 10% 2/2, 20% 7/6, 30% 8/5, 40% 6/5, 50% 1/1
(test 평가 대기 중)

### 3. 8단계 조건부 greedy(I2) 사후 분석
I2는 빈 맵에서 시작했습니다(P/L에서 시작하지 않음). 그래서 'P/L에서 시작했는데 train에서도 나쁘면 구현 문제' 규칙의 전제가 맞지 않습니다. 대신 log에 적힌 train 20 평균이 다시 돌린 값과 같은지로 구현을 점검합니다.

| 절감 | I2 train20 평균 (log, GPU0) | I2 train20 평균 (재실행) | I2 train20 중앙값 | M / P / L train20 평균 (GPU0) | M / P / L train20 중앙값 | I2 test 중앙값 / 평균 | M / P / L test 중앙값 |
|---|---|---|---|---|---|---|---|
| 10% | 2.71e-06 | - | - | 4.81e-06 / 3.00e-06 / 9.54e-06 | 2.14e-06 / 2.11e-06 / 2.31e-06 | 2.92e-06 / 2.45e-05 | 3.31e-06 / 2.13e-06 / 2.98e-06 |
| 20% | 6.39e-04 | - | - | 4.71e-05 / 2.40e-05 / 1.20e-03 | 8.99e-06 / 9.66e-06 / 5.32e-06 | 1.36e-05 / 3.92e-04 | 1.50e-05 / 9.32e-06 / 1.23e-05 |
| 30% | 1.09e-03 | - | - | 6.72e-04 / 4.32e-05 / 6.80e-04 | 1.62e-05 / 1.63e-05 / 1.53e-05 | 5.19e-04 / 1.33e-03 | 2.44e-05 / 1.86e-05 / 2.62e-05 |
| 40% | 3.27e-04 | - | - | 1.26e-03 / 7.17e-04 / 1.25e-03 | 3.17e-05 / 6.67e-05 / 2.31e-05 | 2.61e-04 / 1.13e-03 | 5.44e-05 / 6.67e-05 / 3.96e-05 |
| 50% | 1.27e-03 | - | - | 7.33e-04 / 7.36e-04 / 7.10e-04 | 1.34e-04 / 1.31e-04 / 7.36e-05 | 7.97e-04 / 1.92e-03 | 1.53e-04 / 1.40e-04 / 1.26e-04 |

train 20 평균에서 I2가 P와 L보다 모두 나쁜 구간: 30%, 50% (자기 목표에서도 P/L에 짐 = 5%p 묶음 추가의 탐색 실패; 구현 문제인지는 재실행 값 일치로 판단).

### 4. 극단 call 점검 (부록 지표, 주 지표는 그대로)
(대기 중)

## 해석 노트 (2단계 Q4 최종, test 140개 호출 = Spatial 70 + libero_10 70, eager, GPU1)

- **평균과 전형적 호출의 결론이 다릅니다.**
  - 20/40% 절감에서 U·M은 짝 호출의 78–89%에서 S보다 오차가 작습니다. 중앙값으로는 3–4배 작습니다(median log10 비 −0.46 ~ −0.58).
  - 그러나 소수 호출에서 오차가 1e-2 수준으로 튀어서, 평균은 S보다 크거나 CI가 겹칩니다.
  - 상위 5% 호출이 평균에서 차지하는 비중: U_r4 81%, M_40 82%, S6 29%.
  - 미리 정한 G2(평균)는 실패로 기록했습니다. 3단계는 G2 통과 때의 config 세트(base10, S6, S4, M_40, U_r4, M_60)로 돌려 SR로 판정합니다.
- **suite별 (40%).** 두 suite 모두 같은 패턴입니다.

  | suite | 지표 | S6 | U_r4 | M_40 |
  |---|---|---|---|---|
  | Spatial | 평균 MSE | 2.8e-4 | 6.0e-4 | 7.4e-4 |
  | Spatial | 중앙값 MSE | 2.4e-4 | 7.2e-5 | 6.1e-5 |
  | Spatial | S6보다 낮은 호출 비율 | - | 94% | 91% |
  | libero_10 | 평균 MSE | 2.9e-4 | 3.9e-4 | 3.0e-4 |
  | libero_10 | 중앙값 MSE | 1.7e-4 | 5.4e-5 | 4.3e-5 |
  | libero_10 | S6보다 낮은 호출 비율 | - | 84% | 87% |

- **큰 오차 호출.**
  - 위치: 에피소드 초중반, 호출 2–23번(env step 20–230)입니다. 예: Spatial `t0_i1_c2`, `t2_i1_c6`, `t8_i1_c4`, libero_10 `t8_i4_c18`, `t8_i3_c38`.
  - U_r4와 M_40의 상위 7개 중 4개가 겹칩니다. 재사용 방식보다 "상태"가 원인으로 보입니다.
  - 가설(추정, 미확인): 접근→집기 전환처럼 action chunk가 두 모드로 갈라지는 상태에서는 작은 섭동에도 모드가 바뀝니다. libero_10 task 8은 1단계에서 3/5 실패한 어려운 task입니다.
- **오차끼리의 상관.** 호출별 log-MSE 상관은 S6~S4 0.90, U_r4~S6 0.75, U_r4~M_40 0.69, M_40~S6 0.59입니다.
- **M map이 U보다 낫지 않은 이유(계산값 + 해석).**
  - 단일 칸 민감도(Q3) 합으로 예측한 오차 대비 실제 평균 오차: U_r2 1.6배, U_r4 1.8배, M_20 5.9배, M_40 2.9배.
  - M은 민감도가 낮은 앞쪽 step에 칸을 몰고 연속 재사용도 많이 씁니다(M_40: 142칸 중 64칸이 연속 2번째 칸).
  - Q3는 바로 앞 step 출력을 재사용하는 경우만 쟀습니다. 그래서 2 step 전 출력을 쓰는 연속 재사용의 오차는 과소평가됩니다(추정).
  - 개선 후보(미실행): 연속 재사용 쌍의 민감도를 따로 재거나, 연속 재사용을 금지한 M(상한 약 40%).
- **60%는 비교가 퇴화합니다.**
  - 가드 상한(59.6%)에서는 U_r6 = M_60 = Msim_60 = D_0.5가 같은 map(step 1,2,4,5,7,8의 모든 칸)입니다.
  - S4 대비 평균은 유의하게 높습니다(+2.7e-4 ± 2.1e-4). 중앙값은 비슷합니다(승률 46%).
- **D(online δ, modulation 후 입력 변화 기준).**
  - 20%(실제 17%)에서는 S8과 비슷합니다(승률 78%). 40%(실제 45%)에서는 평균과 중앙값 모두 S6보다 나쁩니다.
  - G1(입력 변화 → 출력 변화)은 0.76으로 높습니다. 그러나 입력 변화로 최종 action 민감도를 예측하는 정도는 Spearman 0.28–0.40으로 약해서, 그 한계가 드러납니다.
- **A(attention만)와 Msim(입력 변화 기준 고정 map)은 S보다 나쁩니다.**
  - A_r5 승률 4%. attention만으로 20%를 채우려면 5개 step의 모든 layer를 비워야 하기 때문입니다.
  - Msim_40 승률 3%.

## 해석 노트 (3단계 폐루프 SR, 2026-12-04 10:18, eager, GPU1, 짝 160 에피소드/config)

- **step 축소는 60%까지 SR을 떨어뜨리지 않습니다.**
  - S6과 S4는 147/160, 148/160으로 10-step의 147/160과 같습니다.
  - 짝 불일치는 6/6, 6/7입니다. 같은 SR이라도 에피소드 12–13개는 결과가 엇갈립니다. 이 정도가 이 표본 크기의 SR 잡음 수준입니다.
  - 따라서 이 체크포인트와 task에서는, 같은 FLOPs 절감에서 "SR 유지"만으로는 재사용과 step 축소를 구분할 수 없습니다.
- **재사용 config는 모두 10-step 이상입니다.**
  - M_40 154/160(불일치 1/8, McNemar p = 0.04, config 5개 다중 비교 보정 전), U_r4 151/160(5/9), M_60(= U_r6) 151/160(3/7).
  - 차이는 주로 libero_10 task 8에서 납니다. 10-step 14/20, S6 13, S4 15에 비해 재사용은 U_r4 16, M_60 17, M_40 18입니다.
  - 가설(추정, 미확인): 앞쪽 step의 출력을 재사용하면 velocity가 step 간에 덜 흔들려(시간 방향 평활화) chunk가 덜 요동칩니다.
  - 확인하려고 평가에 안 쓴 init 20–49에서 재현 실험을 걸어 두었습니다(아래 재현 표).
- **M_40 map 구조.**
  - step 1은 36칸 전부, step 2는 31칸을 재사용합니다. 즉 noise가 큰 앞쪽 두 step을 사실상 step 0의 branch 출력으로 진행합니다.
  - adaRMS, gate, residual, 입력 embedding은 매 step 새로 계산합니다.
  - step 4–5에서는 MLP layer 0–1과 attention 뒤쪽 layer를 계산하고, step 7–8은 일부 MLP(layer 3–9)와 attention(0, 1, 5, 10)만 재사용합니다.
  - Q3 민감도에서도 layer 0–2와 17, 그리고 뒤쪽 step이 가장 민감했습니다.
- **최종 고정 map은 M_40으로 정했습니다**(`results/final_map.json`, `thor/maps/final_map.json`).
  - 근거 1: 40% 절감에서 중앙값 오차가 가장 낮습니다(호출 89%에서 S6보다 낮음).
  - 근거 2: 폐루프 SR이 가장 높습니다.
  - 주의: 평균 action MSE는 S6보다 높습니다(꼬리 호출). 재현 실험 결과에 따라 다시 확인합니다.
- **실제 시간 절감은 아직 모릅니다.**
  - Q1과 latency는 GPU1에 다른 사용자 프로세스가 계속 있어서 규칙상 재지 못했습니다.
  - FLOPs 절감이 시간 절감으로 이어지는지는 Thor(compile)나 GPU1이 비었을 때 측정해야 합니다.
- **10-step은 성공했는데 config가 실패한 에피소드** (config별 최대 2개 재실행, 기록과 동일하게 재현됨).
  - 9개 모두 최대 길이(520 step)까지 가서 시간 초과로 실패했습니다. 대부분 gripper를 2–21번 여닫으며 다시 집기를 반복했습니다.
  - `libero_10_t0_i18`은 S6, S4, M_40, U_r4, M_60 다섯 config 모두에서 실패했고 10-step만 성공했습니다. 방식과 상관없이 작은 섭동에 결과가 갈리는 경계 에피소드입니다.
  - 나머지는 task 8(`t8_i8`, `t8_i10`)과 task 9(`t9_i7`)입니다. step 축소와 재사용이 같은 에피소드에서 실패하기도 합니다(S6과 U_r4 모두 `t8_i8`).
  - GIF: `results/stage3/<config>/discordant/`에 config 쪽과 `base10_same_episode/` 쪽을 함께 저장했습니다.
- **task 8 재현 (평가에 안 쓴 init 20–49, 30 에피소드, eager).**
  - 새 init만: 10-step 23/30, S6 25/30(불일치 2/4, p = 0.69), M_40 26/30(1/4, p = 0.38). 방향은 원래 결과와 같지만 유의하지 않고, S6도 10-step보다 2개 높습니다.
  - 원래 init 0–19와 합치면(n = 50): M_40 44/50 대 10-step 37/50(불일치 1/8, p = 0.039), S6 38/50(5/6, p = 1.0).
  - 합친 수치에는 이 가설을 만든 원래 데이터가 들어 있으므로, 독립 증거는 새 init 부분(유의하지 않음)뿐입니다.
  - 결론: "40% 재사용이 SR을 높인다"는 주장은 근거가 부족합니다. "40% 절감에서 SR을 떨어뜨리지 않는다"(step 축소와 같음)까지만 말할 수 있습니다.

## 해석 노트 (5단계 threshold sweep, 오프라인 action MSE, 2026-12-04 16:50, test 140호출, eager, GPU1)

- **60%가 교차점입니다.**
  - 50%까지는 Mg(민감도 기준 + 연속 재사용 제한)가 같은 절감의 step 축소보다 호출의 78–89%에서 오차가 작습니다. 중앙값으로는 2–5배 작습니다.
  - 60%에서는 둘이 같아집니다(호출의 46%에서 Mg가 낮음).
  - 70% 이상에서는 step 축소가 확실히 낫습니다.
    - 70%: Mg_70 중앙값 1.7e-3 대 S3 1.2e-3. Mg가 낮은 호출은 14%입니다.
    - 80%: 가장 나은 재사용(Mx_80) 6.4e-3 대 S2 2.8e-3
    - 90%: 재사용 0.26 대 S1 9.5e-3. step 0만 계산하는 재사용은 action이 사실상 무너집니다.
- **연속 재사용 제한이 핵심입니다.**
  - 같은 기준에서 제한만 없앤 Mx는 20–60%에서 Mg보다 중앙값이 4–12배 나쁩니다.
  - Q3 단일 칸 민감도는 바로 앞 step 출력을 재사용할 때만 쟀습니다. 그래서 같은 칸을 여러 step 연속으로 재사용할 때의 오차를 과소평가합니다. 앞서 세운 가설을 이 결과가 직접 확인합니다.
- **상한에서는 Mg가 균일 재사용(U)과 같아집니다.**
  - 연속 제한 c에서 최대 절감을 채우려면 모든 layer가 같은 패턴을 따라야 하기 때문입니다. 그래서 Mg_60 = U_r6, Mg_80 = U_r8입니다.
  - 그래서 80%에서는 칸을 흩어 쓰는 Mx가 Mg보다 낫습니다.
- **해석 (추정, 미확인)**
  - step 축소는 매 step 모든 모듈을 같은 입력으로 계산합니다. 적분만 거칠어질 뿐 step 내부는 일관됩니다.
  - 재사용은 residual stream이 바뀌었는데 일부 branch 출력이 옛 step의 것입니다. 생략이 많아지면 이 불일치가 누적됩니다.
  - 이 체크포인트의 flow는 S1(Euler 1 step)도 오차 1e-2 수준일 만큼 직선에 가깝습니다. 그래서 공격적인 절감에서는 step 축소가 유리합니다.
- 폐루프 SR(70/80/90%)은 진행 중입니다. 3단계에서 SR이 action MSE에 둔감했으므로, 최적점은 SR 결과로 판정합니다.

