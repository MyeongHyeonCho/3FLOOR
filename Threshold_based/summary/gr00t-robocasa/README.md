# GR00T N1.6 · RoboCasa24

주요 성공률은 H100에서 조건당 240회로 평가했다. 최고 성공 횟수는 **163/240**이며 해당 조건은 Th 0.94다. Jetson Thor의 E2E P50은 Dense 199.0 ms에서 Th 0.78 136.3 ms로 변했다. Thor E2E P50은 측정한 조건 순서대로 감소했다.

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

4개 denoising 스텝의 레이어별 attention·MLP를 표시한다. 전체 재사용 비율의 분모는 항상 계산하는 step 0을 포함한 256개 셀이다. 인접 Th 그림은 새로 재사용하는 셀과 다시 계산하는 셀을 보여준다.

- Th 0.98 · 0.96의 맵. [PNG](figures/maps/01_threshold_maps_098_096.png) · [PDF](figures/maps/01_threshold_maps_098_096.pdf)
- Th 0.94 · 0.92의 맵. [PNG](figures/maps/01_threshold_maps_094_092.png) · [PDF](figures/maps/01_threshold_maps_094_092.pdf)
- Th 0.90 · 0.88의 맵. [PNG](figures/maps/01_threshold_maps_090_088.png) · [PDF](figures/maps/01_threshold_maps_090_088.pdf)
- Th 0.86 · 0.82의 맵. [PNG](figures/maps/01_threshold_maps_086_082.png) · [PDF](figures/maps/01_threshold_maps_086_082.pdf)
- Th 0.78의 맵. [PNG](figures/maps/01_threshold_maps_078.png) · [PDF](figures/maps/01_threshold_maps_078.pdf)
- 스텝별 attention·MLP 재사용률. [PNG](figures/maps/02_branch_reuse.png) · [PDF](figures/maps/02_branch_reuse.pdf)
- 인접 Th 간 재사용 셀 변화. [PNG](figures/maps/02b_map_changes.png) · [PDF](figures/maps/02b_map_changes.pdf)
- [맵 JSON](maps/) · [원본 SHA-256 인덱스](data/map-index.json) · [조건별 셀 수](data/reuse_by_threshold.csv) · [스텝별 재사용률](data/reuse_by_step.csv) · [인접 Th 변화](data/reuse_map_changes.csv)

[![재사용 셀의 추가와 재계산](figures/maps/02b_map_changes.png)](figures/maps/02b_map_changes.pdf)

## 조건별 수치

| 조건 | H100 성공 | Thor 성공 | Thor E2E P50 | Thor Action P50 | 재사용 셀 |
|---|---:|---:|---:|---:|---:|
| Dense | 156/240 (65.0%) | 15/24 (62.5%) | 199.03 ms | 131.07 ms | 0/256 |
| Th 0.98 | 156/240 (65.0%) | 16/24 (66.7%) | 184.84 ms | 117.39 ms | 38/256 |
| Th 0.96 | 150/240 (62.5%) | 15/24 (62.5%) | 170.71 ms | 103.00 ms | 77/256 |
| Th 0.94 | 163/240 (67.9%) | 15/24 (62.5%) | 162.60 ms | 94.95 ms | 99/256 |
| Th 0.92 | 161/240 (67.1%) | 16/24 (66.7%) | 157.32 ms | 89.75 ms | 111/256 |
| Th 0.90 | 156/240 (65.0%) | 17/24 (70.8%) | 151.00 ms | 83.69 ms | 126/256 |
| Th 0.88 | 161/240 (67.1%) | 15/24 (62.5%) | 148.94 ms | 81.59 ms | 129/256 |
| Th 0.86 | 146/240 (60.8%) | 17/24 (70.8%) | 145.68 ms | 78.13 ms | 137/256 |
| Th 0.82 | 155/240 (64.6%) | 17/24 (70.8%) | 140.47 ms | 72.61 ms | 152/256 |
| Th 0.78 | 144/240 (60.0%) | 17/24 (70.8%) | 136.27 ms | 69.04 ms | 162/256 |

## 원본 및 실행 기록

- [H100 누적 롤아웃 원본](../../H100/additional_thresholds/round2/success_rate/)
- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_robocasa24/models/gr00t-robocasa/)
- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../fixed_clock_validation/)
- [총정리 인덱스](../) · [그림 재현](../reproduction/)
