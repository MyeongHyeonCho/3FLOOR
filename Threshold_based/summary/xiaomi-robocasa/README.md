# Xiaomi-Robotics-1 · RoboCasa24

주요 성공률은 H100에서 조건당 240회로 평가했다. 최고 성공 횟수는 **184/240**이며 해당 조건은 Th 0.86다. Jetson Thor의 E2E P50은 Dense 290.9 ms에서 Th 0.72 221.0 ms로 변했다. Thor E2E P50은 측정한 조건 순서대로 감소했다.

## 성공률

- H100 성공률과 Dense 대비 성공·실패 전환. [PNG](figures/success/success_primary.png) · [PDF](figures/success/success_primary.pdf)
- H100 태스크별 성공 횟수. [PNG](figures/success/success_by_task_primary.png) · [PDF](figures/success/success_by_task_primary.pdf)
- Jetson Thor 성공률과 Dense 대비 전환. [PNG](figures/success/success_thor.png) · [PDF](figures/success/success_thor.pdf)
- [주요 성공률 CSV](data/success_primary.csv) · [태스크별 CSV](data/success_by_task_primary.csv) · [Thor 성공률 CSV](data/success_thor.csv)

[![성공률 및 Dense 대비 전환](figures/success/success_primary.png)](figures/success/success_primary.pdf)

## P50 지연과 배속

Jetson Thor에서는 이전 Dense 입력 24개를 조건당 3회 재생했다. GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz 고정 클록에서 계측 없는 E2E와 VLM·DiT 계측을 별도 패스로 측정했다. Thor 성공률은 이전 시드 0 롤아웃 기준이며, 이 재측정에서는 추가 롤아웃 없이 지연만 측정했다.

- Jetson Thor 정책 호출. [PNG](figures/latency/thor/03_policy_latency.png) · [PDF](figures/latency/thor/03_policy_latency.pdf)
- Jetson Thor Action. [PNG](figures/latency/thor/action_latency.png) · [PDF](figures/latency/thor/action_latency.pdf)
- [Thor P50 CSV](data/latency_thor.csv) · [Action 스텝별 P50](data/action_steps_thor.csv)

[![Jetson Thor E2E P50 지연과 배속](figures/latency/thor/03_policy_latency.png)](figures/latency/thor/03_policy_latency.pdf)

Trade-off의 성공률은 H100, E2E P50은 Jetson Thor 고정 클록 실측값이다. 같은 모델·Th의 고정 맵에 대응하는 값을 하나의 점으로 표시했다. [PNG](figures/tradeoff/06_latency_success.png) · [PDF](figures/tradeoff/06_latency_success.pdf) · [좌표와 측정 장비 CSV](data/success_latency_tradeoff.csv)

## 재사용 맵

5개 denoising 스텝의 레이어별 attention·MLP를 표시한다. 전체 재사용 비율의 분모는 항상 계산하는 step 0을 포함한 360개 셀이다. 인접 Th 그림은 새로 재사용하는 셀과 다시 계산하는 셀을 보여준다.

- Th 0.96 · 0.94의 맵. [PNG](figures/maps/01_threshold_maps_096_094.png) · [PDF](figures/maps/01_threshold_maps_096_094.pdf)
- Th 0.92 · 0.90의 맵. [PNG](figures/maps/01_threshold_maps_092_090.png) · [PDF](figures/maps/01_threshold_maps_092_090.pdf)
- Th 0.88 · 0.86의 맵. [PNG](figures/maps/01_threshold_maps_088_086.png) · [PDF](figures/maps/01_threshold_maps_088_086.pdf)
- Th 0.84 · 0.82의 맵. [PNG](figures/maps/01_threshold_maps_084_082.png) · [PDF](figures/maps/01_threshold_maps_084_082.pdf)
- Th 0.80 · 0.76의 맵. [PNG](figures/maps/01_threshold_maps_080_076.png) · [PDF](figures/maps/01_threshold_maps_080_076.pdf)
- Th 0.72의 맵. [PNG](figures/maps/01_threshold_maps_072.png) · [PDF](figures/maps/01_threshold_maps_072.pdf)
- 스텝별 attention·MLP 재사용률. [PNG](figures/maps/02_branch_reuse.png) · [PDF](figures/maps/02_branch_reuse.pdf)
- 인접 Th 간 재사용 셀 변화. [PNG](figures/maps/02b_map_changes.png) · [PDF](figures/maps/02b_map_changes.pdf)
- [맵 JSON](maps/) · [원본 SHA-256 인덱스](data/map-index.json) · [조건별 셀 수](data/reuse_by_threshold.csv) · [스텝별 재사용률](data/reuse_by_step.csv) · [인접 Th 변화](data/reuse_map_changes.csv)

[![재사용 셀의 추가와 재계산](figures/maps/02b_map_changes.png)](figures/maps/02b_map_changes.pdf)

## 조건별 수치

| 조건 | H100 성공 | Thor 성공 | Thor E2E P50 | Thor Action P50 | 재사용 셀 |
|---|---:|---:|---:|---:|---:|
| Dense | 179/240 (74.6%) | 20/24 (83.3%) | 290.86 ms | 166.69 ms | 0/360 |
| Th 0.96 | 183/240 (76.2%) | 19/24 (79.2%) | 276.80 ms | 152.02 ms | 33/360 |
| Th 0.94 | 179/240 (74.6%) | 19/24 (79.2%) | 271.08 ms | 146.12 ms | 46/360 |
| Th 0.92 | 177/240 (73.8%) | 19/24 (79.2%) | 263.60 ms | 138.64 ms | 63/360 |
| Th 0.90 | 173/240 (72.1%) | 18/24 (75.0%) | 254.39 ms | 129.64 ms | 86/360 |
| Th 0.88 | 170/240 (70.8%) | 15/24 (62.5%) | 248.04 ms | 123.40 ms | 105/360 |
| Th 0.86 | 184/240 (76.7%) | 19/24 (79.2%) | 238.44 ms | 113.94 ms | 135/360 |
| Th 0.84 | 174/240 (72.5%) | 19/24 (79.2%) | 234.85 ms | 110.57 ms | 144/360 |
| Th 0.82 | 177/240 (73.8%) | 18/24 (75.0%) | 232.57 ms | 108.26 ms | 151/360 |
| Th 0.80 | 181/240 (75.4%) | 19/24 (79.2%) | 228.76 ms | 104.36 ms | 162/360 |
| Th 0.76 | 179/240 (74.6%) | 19/24 (79.2%) | 225.18 ms | 100.96 ms | 173/360 |
| Th 0.72 | 175/240 (72.9%) | 19/24 (79.2%) | 221.03 ms | 96.41 ms | 185/360 |

## 원본 및 실행 기록

- [H100 누적 롤아웃 원본](../../H100/additional_thresholds/round2/success_rate/)
- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_robocasa24/models/xiaomi-robocasa/)
- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../fixed_clock_validation/)
- [총정리 인덱스](../) · [그림 재현](../reproduction/)
