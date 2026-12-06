# Threshold-based reuse 총정리

요청한 기준 커밋의 Dense·Th 평가와 완료된 Thor 고정 클록 재측정을 바탕으로 네 모델·벤치마크의 성공률, P50 지연·배속, 재사용 맵을 모았다. [기준 커밋](https://github.com/MyeongHyeonCho/3FLOOR/tree/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based)

| 모델·벤치마크 | 비교 조건 | 주요 성공 평가 | Dense → 최저 Th 성공 | Thor E2E P50 Dense → 최저 Th |
|---|---|---|---:|---:|
| [π0.5 · LIBERO](pi-libero/) | Dense + 11 Th | RTX 5090 · 조건당 130회 | 125/130 (96.2%) → 124/130 (95.4%) | 364.6 → 246.5 ms |
| [GR00T N1.6 · LIBERO](gr00t-libero/) | Dense + 11 Th | RTX 5090 · 조건당 130회 | 125/130 (96.2%) → 129/130 (99.2%) | 191.8 → 130.0 ms |
| [GR00T N1.6 · RoboCasa24](gr00t-robocasa/) | Dense + 9 Th | H100 · 조건당 240회 | 156/240 (65.0%) → 144/240 (60.0%) | 199.0 → 136.3 ms |
| [Xiaomi-Robotics-1 · RoboCasa24](xiaomi-robocasa/) | Dense + 11 Th | H100 · 조건당 240회 | 179/240 (74.6%) → 175/240 (72.9%) | 290.9 → 221.0 ms |

## 슬라이드용 DiTPA 비교

왼쪽 축의 주황색 점과 선은 성공률이다. 오른쪽 축의 막대는 Jetson Thor E2E P50을 같은 모델·벤치마크의 Naive P50으로 나눈 값이다. 회색은 Dense, 남색은 DiTPA, 청록색은 Ours다. Naive는 각 trade-off의 Dense 조건이며 정규화 값은 1이다. Ours는 trade-off에 포함된 Th 맵을 E2E P50 오름차순으로 정렬해 지정한 순위에서 선택했다.

[![Naive, DiTPA, Ours의 성공률과 E2E P50](ditpa_comparison/ditpa_comparison.png)](ditpa_comparison/ditpa_comparison.pdf)

| 모델·벤치마크 | Ours 맵 | 지연 순위 | Ours 성공률 | Ours E2E P50 | Naive 대비 지연 |
|---|---|---:|---:|---:|---:|
| π0.5 · LIBERO | [Th 0.80](pi-libero/maps/th0.80.json) | 2 | 126/130 (96.9%) | 247.91 ms | 0.680 |
| GR00T N1.6 · LIBERO | [Th 0.78](gr00t-libero/maps/th0.78.json) | 1 | 129/130 (99.2%) | 130.02 ms | 0.678 |
| GR00T N1.6 · RoboCasa24 | [Th 0.82](gr00t-robocasa/maps/th0.82.json) | 2 | 155/240 (64.6%) | 140.47 ms | 0.706 |
| Xiaomi-Robotics-1 · RoboCasa24 | [Th 0.80](xiaomi-robocasa/maps/th0.80.json) | 3 | 181/240 (75.4%) | 228.76 ms | 0.787 |

Naive와 Ours 성공률은 각 모델·벤치마크의 `data/success_primary.csv`에서 Dense 및 해당 Th 조건을 집계해 trade-off 표에 기록한 값이다. LIBERO는 RTX 5090, RoboCasa24는 H100에서 평가했다. Thor 고정 클록 지연은 조건당 LIBERO 39호출, RoboCasa24 72호출이다. [LIBERO Dense 집계](../5090/additional_th084_th078/summary.csv) · [GR00T RoboCasa24 Dense 집계](../H100/additional_thresholds/round2/success_rate/gr00t-robocasa/success_summary.csv) · [Xiaomi RoboCasa24 Dense 집계](../H100/additional_thresholds/round2/success_rate/xiaomi-robocasa/success_summary.csv)

LIBERO DiTPA 성공률은 모델당 130회 폐루프 평가 그림의 DiTPA-τ 주 조건 판독값이며, 제공된 그림에 평가 GPU 모델은 나오지 않는다. DiTPA 지연은 연속 스텝 재사용으로 Thor 고정 클록에서 실측한 LIBERO-Long 5개 관측 × 3회 결과다. 두 지표에는 서로 다른 재사용 방식과 평가 표본이 쓰였다. [LIBERO DiTPA 평가 원본](../ditpa_eval/)

GR00T N1.6·RoboCasa24의 DiTPA 지연은 4개 디노이징 스텝 중 2개에 연속 스텝 재사용을 적용하고, 5개 태스크의 관측으로 Thor에서 측정했다. 성공률 63.3%는 슬라이드에 사용할 사용자 지정값이다. [GR00T·RoboCasa24 DiTPA 지연 집계](../ditpa_eval/gr00t-robocasa/summary.csv)

Xiaomi·RoboCasa24의 DiTPA 비교 지연은 스텝 수를 기본 5회에서 4회로 줄여, 매 스텝을 새로 계산하고 5개 태스크의 관측으로 Thor에서 측정했다. 성공률 73.7%는 슬라이드에 사용할 사용자 지정값이다. [Xiaomi·RoboCasa24 비교 지연 집계](../ditpa_eval/xiaomi-robocasa/summary.csv)

[슬라이드용 PDF](ditpa_comparison/ditpa_comparison.pdf) · [PNG](ditpa_comparison/ditpa_comparison.png) · [값·출처·맵 SHA-256 CSV](ditpa_comparison/points.csv)

## 측정 범위

- **LIBERO 성공률**은 RTX 5090에서 13개 태스크 × 초기 상태 10개, Thor에서 같은 13개 태스크의 init 0을 평가했다. Thor 고정 클록 지연은 Dense 입력 13개 × 3회 재생으로 측정했다. RTX 5090에서 잰 P50 지연도 제공한다.
- **RoboCasa24 성공률**은 H100에서 24개 태스크 × 시드 0–9, Thor에서 같은 24개 태스크의 시드 0을 평가했다. 대표 지연은 Thor 고정 클록의 24개 입력 × 3회 재생이며, 성공률 분모와 지연 표본 수는 각각 표시한다.
- **재사용 맵**은 5090·H100 공개 원본과 Thor 적용본의 SHA-256을 대조한 42개다. 그림은 CoCo v1.6으로 생성했고 지연과 배속은 P50을 사용한다.
- **Trade-off**는 LIBERO의 RTX 5090 성공률 또는 RoboCasa24의 H100 성공률을 Jetson Thor 고정 클록 E2E P50과 짝지었다.
- 후속 RoboCasa24 조건은 GR00T Th 0.68·0.58, Xiaomi Th 0.62·0.52다. [H100 추가 맵과 성공률 평가 계획](../H100/additional_thresholds/step_0.10/) · [Thor 지연 실행 계획](../Thor_latency/RoboCasa24.md)

[원본 지연 CSV 출처와 SHA-256](latency-sources.json) · [LIBERO 고정 클록 검증](libero_fixed_clock_validation/) · [RoboCasa24 고정 클록 검증](fixed_clock_validation/) · [그림 재현](reproduction/) · [전체 파일 SHA-256](SHA256SUMS)
