# GR00T N1.6 · LIBERO

주요 성공률은 RTX 5090에서 조건당 130회로 평가했다. 최고 성공 횟수는 **130/130**이며 해당 조건은 Th 0.90, Th 0.84, Th 0.82다. Jetson Thor의 E2E P50은 Dense 248.0 ms에서 Th 0.78 183.4 ms로 변했다. Thor E2E P50의 최저값은 Th 0.94에서 180.3 ms였다.

## 성공률

- RTX 5090 성공률과 Dense 대비 성공·실패 전환. [PNG](figures/success/success_primary.png) · [PDF](figures/success/success_primary.pdf)
- RTX 5090 태스크별 성공 횟수. [PNG](figures/success/success_by_task_primary.png) · [PDF](figures/success/success_by_task_primary.pdf)
- Jetson Thor 성공률과 Dense 대비 전환. [PNG](figures/success/success_thor.png) · [PDF](figures/success/success_thor.pdf)
- [주요 성공률 CSV](data/success_primary.csv) · [태스크별 CSV](data/success_by_task_primary.csv) · [Thor 성공률 CSV](data/success_thor.csv)

[![성공률 및 Dense 대비 전환](figures/success/success_primary.png)](figures/success/success_primary.pdf)

## P50 지연과 배속

RTX 5090은 조건당 130개, Jetson Thor는 조건당 13개 관측을 재생했다. 속도비의 Dense는 각 장비에서 측정한 값이다.

- RTX 5090 정책 호출. [PNG](figures/latency/rtx5090/03_policy_latency.png) · [PDF](figures/latency/rtx5090/03_policy_latency.pdf)
- RTX 5090 Action. [PNG](figures/latency/rtx5090/action_latency.png) · [PDF](figures/latency/rtx5090/action_latency.pdf)
- [RTX 5090 P50 CSV](data/latency_rtx5090.csv) · [Action 스텝별 P50](data/action_steps_rtx5090.csv)

- Jetson Thor 정책 호출. [PNG](figures/latency/thor/03_policy_latency.png) · [PDF](figures/latency/thor/03_policy_latency.pdf)
- Jetson Thor Action. [PNG](figures/latency/thor/action_latency.png) · [PDF](figures/latency/thor/action_latency.pdf)
- [Thor P50 CSV](data/latency_thor.csv) · [Action 스텝별 P50](data/action_steps_thor.csv)

[![Jetson Thor E2E P50 지연과 배속](figures/latency/thor/03_policy_latency.png)](figures/latency/thor/03_policy_latency.pdf)

성공률과 E2E P50을 같은 장비의 결과로 함께 표시했다. [PNG](figures/tradeoff/06_latency_success.png) · [PDF](figures/tradeoff/06_latency_success.pdf)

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
| Dense | 125/130 (96.2%) | 13/13 (100.0%) | 247.98 ms | 139.74 ms | 0/256 |
| Th 0.98 | 129/130 (99.2%) | 13/13 (100.0%) | 230.06 ms | 119.88 ms | 47/256 |
| Th 0.96 | 126/130 (96.9%) | 13/13 (100.0%) | 183.46 ms | 113.26 ms | 81/256 |
| Th 0.94 | 127/130 (97.7%) | 13/13 (100.0%) | 180.28 ms | 111.79 ms | 105/256 |
| Th 0.92 | 127/130 (97.7%) | 13/13 (100.0%) | 223.52 ms | 103.49 ms | 119/256 |
| Th 0.90 | 130/130 (100.0%) | 13/13 (100.0%) | 194.50 ms | 93.84 ms | 130/256 |
| Th 0.88 | 128/130 (98.5%) | 13/13 (100.0%) | 188.62 ms | 93.10 ms | 138/256 |
| Th 0.86 | 126/130 (96.9%) | 13/13 (100.0%) | 185.11 ms | 93.08 ms | 145/256 |
| Th 0.84 | 130/130 (100.0%) | 13/13 (100.0%) | 194.22 ms | 80.90 ms | 147/256 |
| Th 0.82 | 130/130 (100.0%) | 13/13 (100.0%) | 194.09 ms | 83.33 ms | 158/256 |
| Th 0.80 | 127/130 (97.7%) | 12/13 (92.3%) | 188.91 ms | 82.26 ms | 164/256 |
| Th 0.78 | 129/130 (99.2%) | 13/13 (100.0%) | 183.38 ms | 84.80 ms | 169/256 |

## 원본 및 실행 기록

- [RTX 5090 전체 실험](../../5090/additional_th084_th078/) · [기존 모델별 CoCo 그림](../../5090/additional_th084_th078/figures/gr00t-libero/)
- [Jetson Thor 원자료 및 환경 로그](../../5090/thor_latency_libero/models/gr00t-libero/)
- [총정리 인덱스](../) · [그림 재현](../reproduction/)
