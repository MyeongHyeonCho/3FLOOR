# 3FLOOR M40 재사용 맵과 로봇 정책 평가

**2026-12-05 23:46:53 KST 집계.** 새로 실행한 폐루프 에피소드 1,248/1,248개가 끝났다. 각 성공률의 분모는 해당 조건에서 완료한 에피소드 수다. GR00T는 사용자가 최종 선택한 N1.6을 사용했다. [체크포인트와 버전별 검토](checkpoint-sources.ko.md)

| 10스텝 M40 비교 | 기준 성공 | M40 성공 | 완료된 공통 에피소드 | Δ 성공 (%p) |
|---|---:|---:|---:|---:|
| π0.5 · LIBERO (원본 로그) | 147/160 (91.88%) | 154/160 (96.25%) | 160/160 | +4.38 |
| GR00T N1.6 · LIBERO (이번 실행) | 151/160 (94.38%) | 154/160 (96.25%) | 160/160 | +1.88 |
| GR00T N1.6 · Kitchen (이번 실행) | 14/24 (58.33%) | 13/24 (54.17%) | 24/24 | -4.17 |
| Xiaomi-Robotics-1 · Kitchen (이번 실행) | 19/24 (79.17%) | 17/24 (70.83%) | 24/24 | -8.33 |

**GR00T N1.6 · LIBERO**의 같은 160개 에피소드에서 성공 건수는 base10 151회, S6 153회, M40 154회였다. M40의 성공률 차이는 base10 대비 +1.88%p, S6 대비 +0.62%p다.

**GR00T N1.6 · Kitchen**의 같은 24개 에피소드에서 성공 건수는 base10 14회, S6 16회, M40 13회였다. M40의 성공률 차이는 base10 대비 -4.17%p, S6 대비 -12.50%p다.

**Xiaomi-Robotics-1 · Kitchen**의 같은 24개 에피소드에서 성공 건수는 S10 19회, S6 21회, M40 17회였다. M40의 성공률 차이는 S10 대비 -8.33%p, S6 대비 -16.67%p다.

원본 π0.5 기록에서는 M40의 nominal expert MAC이 40.05% 줄었다. Thor 지연 시간 결과는 원본 커밋에 없다. 원본의 성공률 변화는 160개 짝에서 8개 성공 전환과 1개 실패 전환이었고, 15개 비교를 Holm 보정한 p는 0.54688이었다. [원본 파일 검증·분석](reference.ko.md) · [원본 커밋](https://github.com/MyeongHyeonCho/3FLOOR/tree/a7c4c4a1ca42c7b293cebc50acc07dbcefba9186)

GR00T LIBERO는 원본의 태스크·초기 상태·시드·horizon·10-action 재계획을 맞췄다. 3FLOOR가 참조하는 과거 `run_rollouts.py`는 배포본에 없어 고정 LeRobot 래퍼와 GR00T용 관측·액션 변환을 사용했다. GR00T Kitchen에는 NVIDIA 기본 체크포인트, Xiaomi Kitchen에는 공식 RoboCasa 전용 체크포인트를 사용했다. GR00T LIBERO에만 커뮤니티 파인튜닝 가중치를 사용했다. [LIBERO 구현·검증 범위](groot/n16/README.md) · [24개 Kitchen 태스크](robocasa24.json)

한 시드씩 검사한 Kitchen 성공률은 이 24가지 초기 조건의 관측값이다. NVIDIA가 공개한 GR00T N1.6 Kitchen 평균 66.22%와 Xiaomi가 공개한 1,781/2,400 (74.21%)는 게시자의 별도 평가다. [NVIDIA 공식 평가](https://github.com/NVIDIA/Isaac-GR00T/blob/n1d6/examples/robocasa/README.md) · [Xiaomi 공식 로그](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/eval_robocasa/eval_logs/merged_results.json)

## 스텝·층별 M40 재사용 맵

이번 이식은 eager 실행에서 action expert 분기 출력의 재사용과 Euler step 축소를 비교한다. π0.5의 Thor용 time-conditioning 사전 계산, 빈 카메라 제거, 언어 padding 축소, torch.compile은 이번 세 모델·벤치마크 조합의 측정 설정에 포함되지 않았다.

한 셀은 한 denoising 스텝의 한 층에서 attention 또는 MLP 하나를 가리킨다. 색칠한 셀에서는 그 분기가 마지막으로 계산한 출력을 사용한다. 모델·벤치마크별 고정 관측에서 단일 셀을 치환하고 최종 정규화 액션의 MSE를 측정한 뒤, 목표 expert MAC 절감률과 첫·끝 스텝 계산, 최대 2회 연속 재사용 조건을 적용했다.

| 대상 | 기준 스텝 | 층 | 생략 attention 셀 | 생략 MLP 셀 | 전체 expert 1스텝 (G MAC) | 같은 스텝 수 대비 감소 | 파일 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| π0.5 · LIBERO (원본) | 10 | 18 | 62 | 80 | 약 19.4 | 40.05% | [그림](../M40_results/pi05_reference_M40.png) · [PDF](../M40_results/pi05_reference_M40.pdf) · [셀 CSV](../M40_results/pi05_reference_M40.csv) |
| GR00T N1.6 · LIBERO | 10 | 32 | 78 | 141 | 64.398 | 40.08% | [그림](../M40_results/groot16_libero_M40.png) · [PDF](../M40_results/groot16_libero_M40.pdf) · [셀 CSV](../M40_results/groot16_libero_M40.csv) |
| GR00T N1.6 · LIBERO | 4 | 32 | 28 | 62 | 64.398 | 40.22% | [그림](../M40_results/groot16_libero_native_M40.png) · [PDF](../M40_results/groot16_libero_native_M40.pdf) · [셀 CSV](../M40_results/groot16_libero_native_M40.csv) |
| GR00T N1.6 · Kitchen | 10 | 32 | 68 | 156 | 73.332 | 40.20% | [그림](../M40_results/groot16_robocasa_M40.png) · [PDF](../M40_results/groot16_robocasa_M40.pdf) · [셀 CSV](../M40_results/groot16_robocasa_M40.csv) |
| GR00T N1.6 · Kitchen | 4 | 32 | 35 | 64 | 73.332 | 40.24% | [그림](../M40_results/groot16_robocasa_native_M40.png) · [PDF](../M40_results/groot16_robocasa_native_M40.pdf) · [셀 CSV](../M40_results/groot16_robocasa_native_M40.csv) |
| Xiaomi-Robotics-1 · Kitchen | 10 | 36 | 0 | 200 | 7.515 | 40.19% | [그림](../M40_results/xiaomi_robocasa_M40.png) · [PDF](../M40_results/xiaomi_robocasa_M40.pdf) · [셀 CSV](../M40_results/xiaomi_robocasa_M40.csv) |
| Xiaomi-Robotics-1 · Kitchen | 5 | 36 | 72 | 72 | 7.515 | 39.84% | [그림](../M40_results/xiaomi_robocasa_native_M40.png) · [PDF](../M40_results/xiaomi_robocasa_native_M40.pdf) · [셀 CSV](../M40_results/xiaomi_robocasa_native_M40.csv) |

MAC은 모델 구조·입력 길이에 따른 예상 곱셈-누산 수다. 표의 분모는 해당 모델의 같은 스텝 수에서 재사용 없이 계산한 expert 전체다. VLM과 시뮬레이터는 제외한다. 고정 입력·노이즈로 피팅한 맵과 스텝 수만 줄인 조건을 폐루프에서 각각 시험했다. [원본 π0.5 분석](reference.ko.md)

보정 입력 평균에서 한 층의 1회 분기 비용(G MAC)은 다음과 같다. GR00T N1.6 · LIBERO (attention 0.4893~1.5690, MLP 0.9626), GR00T N1.6 · Kitchen (attention 0.4893~2.1274, MLP 0.9626), Xiaomi-Robotics-1 · Kitchen (attention 0.0569, MLP 0.1510).

[10스텝 M40 맵 모음 PDF](../M40_results/M40_maps.pdf)

## 폐루프 태스크 성공률

성공·실패가 확정된 에피소드만 분모에 넣었다. 진행 중인 조건의 현재 성공률은 완료된 태스크의 구성에 따라 달라진다. LIBERO는 Spatial 10태스크×10개 초기 상태와 LIBERO-10의 태스크 0·8·9×20개 초기 상태를 쓴다. Kitchen은 24태스크마다 시드 0을 한 번 실행한다.

| 모델·환경 | 조건 | 완료/계획 | 성공/완료 (성공률) | Spatial · LIBERO-10 성공/완료 |
| --- | --- | --- | --- | --- |
| GR00T N1.6 · LIBERO | base10 | 160/160 | 151/160 (94.38%) | 99/100 · 52/60 |
| GR00T N1.6 · LIBERO | M_40 | 160/160 | 154/160 (96.25%) | 98/100 · 56/60 |
| GR00T N1.6 · LIBERO | S6 | 160/160 | 153/160 (95.62%) | 99/100 · 54/60 |
| GR00T N1.6 · LIBERO | S4 | 160/160 | 154/160 (96.25%) | 97/100 · 57/60 |
| GR00T N1.6 · LIBERO | U_r4 | 160/160 | 152/160 (95.00%) | 98/100 · 54/60 |
| GR00T N1.6 · LIBERO | M_60 | 160/160 | 153/160 (95.62%) | 97/100 · 56/60 |
| GR00T N1.6 · Kitchen | base10 | 24/24 | 14/24 (58.33%) | — |
| GR00T N1.6 · Kitchen | S6 | 24/24 | 16/24 (66.67%) | — |
| GR00T N1.6 · Kitchen | M_40 | 24/24 | 13/24 (54.17%) | — |
| GR00T N1.6 · Kitchen | native4 | 24/24 | 15/24 (62.50%) | — |
| GR00T N1.6 · Kitchen | S2 | 24/24 | 16/24 (66.67%) | — |
| GR00T N1.6 · Kitchen | N4_native_M_40 | 24/24 | 15/24 (62.50%) | — |
| Xiaomi-Robotics-1 · Kitchen | S10 | 24/24 | 19/24 (79.17%) | — |
| Xiaomi-Robotics-1 · Kitchen | S6 | 24/24 | 21/24 (87.50%) | — |
| Xiaomi-Robotics-1 · Kitchen | M40_N10 | 24/24 | 17/24 (70.83%) | — |
| Xiaomi-Robotics-1 · Kitchen | S5 | 24/24 | 19/24 (79.17%) | — |
| Xiaomi-Robotics-1 · Kitchen | S3 | 24/24 | 19/24 (79.17%) | — |
| Xiaomi-Robotics-1 · Kitchen | M40_N5 | 24/24 | 16/24 (66.67%) | — |

### 동일 에피소드에서 바뀐 결과

비교할 두 조건에서 모두 끝난 에피소드만 짝지었다. 성공 전환은 기준 실패→비교 성공, 실패 전환은 기준 성공→비교 실패다. p는 불일치 쌍의 양측 exact McNemar 원값이다. 예정 에피소드를 모두 마친 비교에서만 p를 표시하며 이 표의 다중 비교에는 보정하지 않았다.

| 대상 | 기준 → 비교 | 쌍/계획 | 성공 건수 | 차이 (%p) | 성공 전환 | 실패 전환 | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GR00T N1.6 · LIBERO | base10 → M_40 | 160/160 | 151 → 154 | +1.88 | 5 | 2 | 0.4531 |
| GR00T N1.6 · LIBERO | base10 → S6 | 160/160 | 151 → 153 | +1.25 | 6 | 4 | 0.7539 |
| GR00T N1.6 · LIBERO | base10 → S4 | 160/160 | 151 → 154 | +1.88 | 7 | 4 | 0.5488 |
| GR00T N1.6 · LIBERO | base10 → U_r4 | 160/160 | 151 → 152 | +0.62 | 5 | 4 | 1 |
| GR00T N1.6 · LIBERO | base10 → M_60 | 160/160 | 151 → 153 | +1.25 | 6 | 4 | 0.7539 |
| GR00T N1.6 · LIBERO | S6 → M_40 | 160/160 | 153 → 154 | +0.62 | 3 | 2 | 1 |
| GR00T N1.6 · Kitchen | base10 → M_40 | 24/24 | 14 → 13 | -4.17 | 1 | 2 | 1 |
| GR00T N1.6 · Kitchen | base10 → S6 | 24/24 | 14 → 16 | +8.33 | 5 | 3 | 0.7266 |
| GR00T N1.6 · Kitchen | S6 → M_40 | 24/24 | 16 → 13 | -12.50 | 2 | 5 | 0.4531 |
| GR00T N1.6 · Kitchen | native4 → N4_native_M_40 | 24/24 | 15 → 15 | +0.00 | 3 | 3 | 1 |
| GR00T N1.6 · Kitchen | native4 → S2 | 24/24 | 15 → 16 | +4.17 | 4 | 3 | 1 |
| GR00T N1.6 · Kitchen | S2 → N4_native_M_40 | 24/24 | 16 → 15 | -4.17 | 2 | 3 | 1 |
| Xiaomi-Robotics-1 · Kitchen | S10 → M40_N10 | 24/24 | 19 → 17 | -8.33 | 2 | 4 | 0.6875 |
| Xiaomi-Robotics-1 · Kitchen | S10 → S6 | 24/24 | 19 → 21 | +8.33 | 2 | 0 | 0.5 |
| Xiaomi-Robotics-1 · Kitchen | S6 → M40_N10 | 24/24 | 21 → 17 | -16.67 | 0 | 4 | 0.125 |
| Xiaomi-Robotics-1 · Kitchen | S5 → M40_N5 | 24/24 | 19 → 16 | -12.50 | 0 | 3 | 0.25 |
| Xiaomi-Robotics-1 · Kitchen | S5 → S3 | 24/24 | 19 → 19 | +0.00 | 1 | 1 | 1 |
| Xiaomi-Robotics-1 · Kitchen | S3 → M40_N5 | 24/24 | 19 → 16 | -12.50 | 0 | 3 | 0.25 |

Xiaomi의 기준·변형 96쌍에서 물리 초기 상태 불일치 0건, 지시문 불일치 0건, 원시 RGB·proprio 결합 해시 불일치 7건이었다. OpenSingleDoor 재설정 감사에서 물리 상태와 scene XML이 같아도 렌더링의 일부 8비트 채널 값이 최대 1만큼 달랐다. [재설정 감사](xiaomi/reset_audit/summary.json)

GR00T Kitchen의 6개 조건에서 초기 물리 상태 해시와 지시문은 태스크별로 일치했다. base10과 M40은 20/24개 태스크에서 초기 RGB 해시까지 일치했다. 나머지 4개 태스크에서는 초기 렌더링 바이트에 차이가 있었다. [에피소드·재사용 횟수 검증](groot16-robocasa/results/audit.json)

두 Kitchen 모델의 10스텝 기준선이 끝난 공통 태스크 24개 중 초기 물리 상태 해시 일치 24개, 언어 지시 일치 24개다. GR00T는 추론당 최대 8개 액션을 실행하고 호출별 고정 노이즈를 사용한다. Xiaomi는 최대 10개 액션과 모델 노이즈 시드 42를 사용한다. 동일 태스크에서 정책별 관측 표현과 행동 주기가 다르므로 최적화 효과를 판단할 때 모델 내부의 짝 비교를 우선한다. [GR00T Kitchen 실행](groot16-robocasa/run.py) · [Xiaomi Kitchen 실행](xiaomi/run_sim.py)

[짝 비교 코드](compare_episodes.py) · [GR00T LIBERO 에피소드](groot/n16/results/libero/) · [GR00T Kitchen 에피소드](groot16-robocasa/results/episodes.jsonl) · [Xiaomi 태스크별 결과](xiaomi/results/paired_24tasks.csv)

## 고정 관측에서의 액션 오차

같은 모델·관측·노이즈에서 변형과 기준의 최종 정규화 액션 청크를 비교했다. GR00T LIBERO는 16×7, GR00T Kitchen은 16×12, Xiaomi Kitchen은 10×7 좌표다. 단위와 샘플 구성이 달라 모델 간 MSE의 절댓값은 직접 비교하기 어렵다.

| 대상 | 기준 | 비교 | 검증 관측 수 | 평균 MSE | 중앙값 MSE |
| --- | --- | --- | --- | --- | --- |
| GR00T · LIBERO | base10 | S6 | 140 | 0.00126982 | 0.0001337 |
| GR00T · LIBERO | base10 | M_40 | 140 | 0.00143816 | 5.47587e-05 |
| GR00T · LIBERO | base10 | S4 | 140 | 0.0021439 | 0.000597572 |
| GR00T · LIBERO | base10 | U_r4 | 140 | 0.00156413 | 4.037e-05 |
| GR00T · LIBERO | base10 | M_60 | 140 | 0.00211418 | 0.000331105 |
| GR00T · LIBERO | native4 | S2 | 140 | 0.0027617 | 0.000946847 |
| GR00T · LIBERO | native4 | N4_native_M_40 | 140 | 0.00137067 | 0.000240967 |
| GR00T · Kitchen | base10 | S6 | 24 | 0.000188311 | 0.000109289 |
| GR00T · Kitchen | base10 | M_40 | 24 | 0.000121262 | 6.23026e-05 |
| GR00T · Kitchen | native4 | S2 | 24 | 0.00173572 | 0.000991809 |
| GR00T · Kitchen | native4 | N4_native_M_40 | 24 | 0.00116182 | 0.000285242 |
| Xiaomi · Kitchen | S10 | S6 | 5 | 0.000710152 | 0.000775675 |
| Xiaomi · Kitchen | S10 | M40_N10 | 5 | 0.000531602 | 0.000560938 |
| Xiaomi · Kitchen | S5 | S3 | 5 | 0.00226512 | 0.00250939 |
| Xiaomi · Kitchen | S5 | M40_N5 | 5 | 0.00045133 | 0.000466068 |

GR00T LIBERO의 M40은 140개 검증 호출 중 124개에서 S6보다 기준 액션에 가까웠다. M40 오차 합계의 95.3%가 상위 5% 호출에 집중돼 평균 MSE는 S6보다 컸다. [호출별 결과 집계](groot/n16/results/calibration/offline_test_summary.json)

- GR00T LIBERO는 기준 롤아웃 35개에서 train/test 호출을 나눈다. 맵은 suite별 10개씩 총 20개 train 호출로 피팅하고, test 140개 호출을 따로 집계한다. 같은 에피소드의 서로 다른 시점이 양쪽에 들어갈 수 있다. [호출 목록](groot/n16/results/calibration/split.json)
- GR00T Kitchen은 시드 100의 20개 태스크 초기 관측으로 피팅하고 시드 101의 24개 태스크 초기 관측으로 검증한다. [샘플러](groot16-robocasa/sim_worker.py) · [검증 원자료](groot16-robocasa/results/heldout.json)
- Xiaomi Kitchen은 시드 100의 5개 태스크 롤아웃에서 4개 호출씩 피팅하고, 같은 궤적에서 제외한 호출 하나씩을 검증에 사용했다. 검증 분모는 5개 프레임이다. [검증 원자료](xiaomi/maps/heldout_replay.json)

## RTX 5090 지연 시간

실제 저장 관측을 사용해 태스크·비교 조건당 두 번씩 추론했다. 측정을 위해 시뮬레이터를 다시 돌린 횟수는 0회다. 매 측정은 배치 1에서 GPU 동기화로 끝냈다. 표는 한 조건의 모든 태스크 호출을 합친 중앙값이다.

| 모델·벤치마크 | 조건 | 측정 호출 수 | expert 중앙값 (ms) | 모델 호출 중앙값 (ms) | 시간 기준 | 모델 호출 배속 |
| --- | --- | --- | --- | --- | --- | --- |
| GR00T N1.6 · LIBERO | base10 | 26 | 140.31 | 166.03 | base10 | 1.00× |
| GR00T N1.6 · LIBERO | M_40 | 26 | 110.10 | 136.40 | base10 | 1.22× |
| GR00T N1.6 · LIBERO | S6 | 26 | 85.75 | 112.21 | base10 | 1.48× |
| GR00T N1.6 · LIBERO | S4 | 26 | 56.97 | 82.61 | base10 | 2.01× |
| GR00T N1.6 · LIBERO | U_r4 | 26 | 100.76 | 126.63 | base10 | 1.31× |
| GR00T N1.6 · LIBERO | M_60 | 26 | 79.76 | 105.40 | base10 | 1.58× |
| GR00T N1.6 · Kitchen | base10 | 48 | 135.11 | 162.82 | base10 | 1.00× |
| GR00T N1.6 · Kitchen | S6 | 48 | 81.82 | 110.05 | base10 | 1.48× |
| GR00T N1.6 · Kitchen | M_40 | 48 | 106.07 | 133.95 | base10 | 1.22× |
| GR00T N1.6 · Kitchen | native4 | 48 | 54.80 | 82.36 | native4 | 1.00× |
| GR00T N1.6 · Kitchen | S2 | 48 | 27.55 | 55.30 | native4 | 1.49× |
| GR00T N1.6 · Kitchen | N4_native_M_40 | 48 | 41.06 | 68.94 | native4 | 1.19× |
| Xiaomi-Robotics-1 · Kitchen | S10 | 48 | 124.53 | 168.08 | S10 | 1.00× |
| Xiaomi-Robotics-1 · Kitchen | S6 | 48 | 74.86 | 117.13 | S10 | 1.44× |
| Xiaomi-Robotics-1 · Kitchen | M40_N10 | 48 | 109.42 | 153.62 | S10 | 1.09× |
| Xiaomi-Robotics-1 · Kitchen | S5 | 48 | 62.45 | 105.25 | S5 | 1.00× |
| Xiaomi-Robotics-1 · Kitchen | S3 | 48 | 37.40 | 79.48 | S5 | 1.32× |
| Xiaomi-Robotics-1 · Kitchen | M40_N5 | 48 | 44.17 | 86.61 | S5 | 1.22× |

LIBERO 13태스크는 조건당 26회, Kitchen 24태스크는 모델·조건당 48회다. 워밍업은 조건당 한 번이며 집계에서 뺐다. GR00T는 관측 입력부터 액션 반환까지, Xiaomi는 카메라 crop·processor·장치 전송·모델·액션 디코딩까지 측정했다. expert는 같은 호출 안에서 GPU 이벤트로 측정했다. 속도 변화는 같은 모델·벤치마크 안에서 비교했다.

[GR00T LIBERO 원자료](groot/n16/results/latency_brief.json) · [GR00T Kitchen 원자료](groot16-robocasa/results/latency_brief.json) · [Xiaomi Kitchen 원자료](xiaomi/results/latency_brief.json)

## 재현 자료

- 원본 아카이브의 376개 파일, 배포 스크립트, Thor 설정 및 누락된 의존성은 별도 보고서에 기록했다. [다운로드 원본](source_archive.md) · [압축 해제본](source_archive.md) · [원본 분석](reference.ko.md)
- 최신 폐루프 완료 건수는 진행 스크립트로 확인할 수 있다. 이 보고서는 저장된 원자료를 다시 읽어 원자적으로 교체한다. [진행 확인](progress.py) · [보고서 갱신](build_report.py) · [Xiaomi 상세 보고](xiaomi/report.ko.md)
