# GR00T N1.6 · LIBERO

주요 성공률은 RTX 5090에서 조건당 130회로 평가했다. 최고 성공 횟수는 **130/130**이며 해당 조건은 Th 0.90, Th 0.84, Th 0.82다. Jetson Thor의 E2E P50은 Dense 191.8 ms에서 Th 0.78 130.0 ms로 변했다. Thor E2E P50은 측정한 조건 순서대로 감소했다.

## 성공률

- RTX 5090 성공률과 Dense 대비 성공·실패 전환. [PNG](figures/success/success_primary.png) · [PDF](figures/success/success_primary.pdf)
- RTX 5090 태스크별 성공 횟수. [PNG](figures/success/success_by_task_primary.png) · [PDF](figures/success/success_by_task_primary.pdf)
- Jetson Thor 성공률과 Dense 대비 전환. [PNG](figures/success/success_thor.png) · [PDF](figures/success/success_thor.pdf)
- [주요 성공률 CSV](data/success_primary.csv) · [태스크별 CSV](data/success_by_task_primary.csv) · [Thor 성공률 CSV](data/success_thor.csv)

[![성공률 및 Dense 대비 전환](figures/success/success_primary.png)](figures/success/success_primary.pdf)

## P50 지연과 배속

RTX 5090은 조건당 130회 추론했다. Jetson Thor 고정 클록 재측정은 모델마다 Dense 관측 13개를 조건당 3회 교차 재생했다. E2E와 VLM·Action 계측은 각각 조건당 39회이며, 배속의 Dense는 같은 장비와 패스에서 측정했다.

- RTX 5090 정책 호출. [PNG](figures/latency/rtx5090/03_policy_latency.png) · [PDF](figures/latency/rtx5090/03_policy_latency.pdf)
- RTX 5090 Action. [PNG](figures/latency/rtx5090/action_latency.png) · [PDF](figures/latency/rtx5090/action_latency.pdf)
- [RTX 5090 P50 CSV](data/latency_rtx5090.csv) · [Action 스텝별 P50](data/action_steps_rtx5090.csv)

- Jetson Thor 정책 호출. [PNG](figures/latency/thor/03_policy_latency.png) · [PDF](figures/latency/thor/03_policy_latency.pdf)
- Jetson Thor Action. [PNG](figures/latency/thor/action_latency.png) · [PDF](figures/latency/thor/action_latency.pdf)
- [Thor P50 CSV](data/latency_thor.csv) · [Action 스텝별 P50](data/action_steps_thor.csv)

[![Jetson Thor E2E P50 지연과 배속](figures/latency/thor/03_policy_latency.png)](figures/latency/thor/03_policy_latency.pdf)

Trade-off의 성공률은 RTX 5090, E2E P50은 Jetson Thor 고정 클록 실측값이다. 같은 모델·Th의 고정 맵에 대응하는 값을 하나의 점으로 표시했다. [PNG](figures/tradeoff/06_latency_success.png) · [PDF](figures/tradeoff/06_latency_success.pdf) · [좌표와 측정 장비 CSV](data/success_latency_tradeoff.csv)

## 재사용 맵

4개 denoising 스텝의 레이어별 attention·MLP를 표시한다. 전체 재사용 비율의 분모는 항상 계산하는 step 0을 포함한 256개 셀이다. 인접 Th 그림은 새로 재사용하는 셀과 다시 계산하는 셀을 보여준다.

- Th 0.98 · 0.96의 맵. [PNG](figures/maps/01_threshold_maps_098_096.png) · [PDF](figures/maps/01_threshold_maps_098_096.pdf)
- Th 0.94 · 0.92의 맵. [PNG](figures/maps/01_threshold_maps_094_092.png) · [PDF](figures/maps/01_threshold_maps_094_092.pdf)
- Th 0.90 · 0.88의 맵. [PNG](figures/maps/01_threshold_maps_090_088.png) · [PDF](figures/maps/01_threshold_maps_090_088.pdf)
- Th 0.86 · 0.84의 맵. [PNG](figures/maps/01_threshold_maps_086_084.png) · [PDF](figures/maps/01_threshold_maps_086_084.pdf)
- Th 0.82 · 0.80의 맵. [PNG](figures/maps/01_threshold_maps_082_080.png) · [PDF](figures/maps/01_threshold_maps_082_080.pdf)
- Th 0.78의 맵. [PNG](figures/maps/01_threshold_maps_078.png) · [PDF](figures/maps/01_threshold_maps_078.pdf)
- 스텝별 attention·MLP 재사용률. [PNG](figures/maps/02_branch_reuse.png) · [PDF](figures/maps/02_branch_reuse.pdf)
- 인접 Th 간 재사용 셀 변화. [PNG](figures/maps/02b_map_changes.png) · [PDF](figures/maps/02b_map_changes.pdf)
- [맵 JSON](maps/) · [원본 SHA-256 인덱스](data/map-index.json) · [조건별 셀 수](data/reuse_by_threshold.csv) · [스텝별 재사용률](data/reuse_by_step.csv) · [인접 Th 변화](data/reuse_map_changes.csv)

[![재사용 셀의 추가와 재계산](figures/maps/02b_map_changes.png)](figures/maps/02b_map_changes.pdf)

## 조건별 수치

| 조건 | RTX 5090 성공 | Thor 성공 | Thor E2E P50 | Thor Action P50 | 재사용 셀 |
|---|---:|---:|---:|---:|---:|
| Dense | 125/130 (96.2%) | 13/13 (100.0%) | 191.84 ms | 130.51 ms | 0/256 |
| Th 0.98 | 129/130 (99.2%) | 13/13 (100.0%) | 178.51 ms | 116.87 ms | 47/256 |
| Th 0.96 | 126/130 (96.9%) | 13/13 (100.0%) | 167.74 ms | 106.39 ms | 81/256 |
| Th 0.94 | 127/130 (97.7%) | 13/13 (100.0%) | 159.29 ms | 97.41 ms | 105/256 |
| Th 0.92 | 127/130 (97.7%) | 13/13 (100.0%) | 152.17 ms | 90.33 ms | 119/256 |
| Th 0.90 | 130/130 (100.0%) | 13/13 (100.0%) | 147.56 ms | 85.50 ms | 130/256 |
| Th 0.88 | 128/130 (98.5%) | 13/13 (100.0%) | 144.29 ms | 82.07 ms | 138/256 |
| Th 0.86 | 126/130 (96.9%) | 13/13 (100.0%) | 140.20 ms | 78.46 ms | 145/256 |
| Th 0.84 | 130/130 (100.0%) | 13/13 (100.0%) | 139.37 ms | 77.08 ms | 147/256 |
| Th 0.82 | 130/130 (100.0%) | 13/13 (100.0%) | 134.71 ms | 72.74 ms | 158/256 |
| Th 0.80 | 127/130 (97.7%) | 12/13 (92.3%) | 131.95 ms | 69.50 ms | 164/256 |
| Th 0.78 | 129/130 (99.2%) | 13/13 (100.0%) | 130.02 ms | 67.72 ms | 169/256 |

## 원본 및 실행 기록

- [RTX 5090 전체 실험](../../5090/additional_th084_th078/) · [기존 모델별 CoCo 그림](../../5090/additional_th084_th078/figures/gr00t-libero/)
- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_libero/models/gr00t-libero/)
- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../libero_fixed_clock_validation/)
- [총정리 인덱스](../) · [그림 재현](../reproduction/)
