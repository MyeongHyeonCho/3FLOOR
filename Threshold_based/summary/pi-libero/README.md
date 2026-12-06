# π0.5 · LIBERO

주요 성공률은 RTX 5090에서 조건당 130회로 평가했다. 최고 성공 횟수는 **129/130**이며 해당 조건은 Th 0.96다. Jetson Thor의 E2E P50은 Dense 364.6 ms에서 Th 0.78 246.5 ms로 변했다. Thor E2E P50은 측정한 조건 순서대로 감소했다.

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

10개 denoising 스텝의 레이어별 attention·MLP를 표시한다. 전체 재사용 비율의 분모는 항상 계산하는 step 0을 포함한 360개 셀이다. 인접 Th 그림은 새로 재사용하는 셀과 다시 계산하는 셀을 보여준다.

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
| Dense | 125/130 (96.2%) | 13/13 (100.0%) | 364.62 ms | 209.37 ms | 0/360 |
| Th 0.98 | 126/130 (96.9%) | 13/13 (100.0%) | 299.36 ms | 145.33 ms | 157/360 |
| Th 0.96 | 129/130 (99.2%) | 13/13 (100.0%) | 277.28 ms | 123.68 ms | 212/360 |
| Th 0.94 | 123/130 (94.6%) | 13/13 (100.0%) | 269.04 ms | 115.67 ms | 231/360 |
| Th 0.92 | 126/130 (96.9%) | 12/13 (92.3%) | 263.67 ms | 109.93 ms | 247/360 |
| Th 0.90 | 126/130 (96.9%) | 13/13 (100.0%) | 259.15 ms | 106.42 ms | 256/360 |
| Th 0.88 | 125/130 (96.2%) | 12/13 (92.3%) | 256.26 ms | 102.47 ms | 264/360 |
| Th 0.86 | 124/130 (95.4%) | 13/13 (100.0%) | 255.79 ms | 102.47 ms | 265/360 |
| Th 0.84 | 124/130 (95.4%) | 13/13 (100.0%) | 251.30 ms | 97.76 ms | 277/360 |
| Th 0.82 | 126/130 (96.9%) | 12/13 (92.3%) | 250.69 ms | 97.31 ms | 278/360 |
| Th 0.80 | 126/130 (96.9%) | 13/13 (100.0%) | 247.91 ms | 94.92 ms | 283/360 |
| Th 0.78 | 124/130 (95.4%) | 13/13 (100.0%) | 246.48 ms | 93.61 ms | 288/360 |

## 원본 및 실행 기록

- [RTX 5090 전체 실험](../../5090/additional_th084_th078/) · [기존 모델별 CoCo 그림](../../5090/additional_th084_th078/figures/pi-libero/)
- [Jetson Thor 이전 동적 클록 실험](../../5090/thor_latency_libero/models/pi-libero/)
- [Thor 고정 클록 재측정 원자료](data/fixed_clock_raw/) · [공통 클록·환경·검증 기록](../libero_fixed_clock_validation/)
- [총정리 인덱스](../) · [그림 재현](../reproduction/)
