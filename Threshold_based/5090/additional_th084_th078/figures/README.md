# RTX 5090 · LIBERO 코사인 임계값 12개 조건 비교

Dense와 Th 0.98부터 0.78까지 0.02 간격의 11개 재사용 조건을 비교한다. 0.84, 0.82, 0.80, 0.78의 고정 맵은 앞선 조건과 동일한 프로파일 26개 에피소드와 호출별 코사인의 에피소드 가중 P10을 사용한다.

각 모델·조건의 폐루프 성공률은 13개 태스크에서 초기 상태 10개씩 평가한 130회가 기준이다. 지연시간은 시뮬레이터를 제외한 전체 정책 호출 시간이다. GPU 독립 실행에서 워밍업 3회 후 각 평가 에피소드의 첫 dense 관측·고정 노이즈로 130회 측정했다. 속도비는 dense P50을 해당 조건 P50으로 나눈 값이다.

두 모델의 성공률·P50·P90 비교. [PNG](00_twelve_condition_overview.png) · [PDF](00_twelve_condition_overview.pdf) · [24개 모델·조건 수치](twelve_condition_results.csv)

단계별 재사용률 도표에서 All은 첫 단계를 포함한 전체 평균이다. [분기·단계별 정확한 재사용 수와 비율](branch_reuse_by_step.csv)

## π0.5 · 10단계

- Th 0.84·0.82의 레이어·단계별 재사용 맵. [PNG](pi-libero/01a_extension_maps_084_082.png) · [PDF](pi-libero/01a_extension_maps_084_082.pdf)
- Th 0.80·0.78의 레이어·단계별 재사용 맵. [PNG](pi-libero/01b_extension_maps_080_078.png) · [PDF](pi-libero/01b_extension_maps_080_078.pdf)
- 11개 임계값의 단계별 attention·MLP 재사용률. [PNG](pi-libero/02_branch_reuse.png) · [PDF](pi-libero/02_branch_reuse.pdf)
- 12개 조건의 정책 호출 P50·P90과 P50 속도비. [PNG](pi-libero/03_policy_latency.png) · [PDF](pi-libero/03_policy_latency.pdf)
- 전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수. [PNG](pi-libero/04_success_and_transitions.png) · [PDF](pi-libero/04_success_and_transitions.pdf)
- 태스크·스위트별 성공 횟수. [PNG](pi-libero/05_success_by_task.png) · [PDF](pi-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](pi-libero/06_latency_success.png) · [PDF](pi-libero/06_latency_success.pdf)

## GR00T N1.6 · 4단계

- Th 0.84·0.82의 레이어·단계별 재사용 맵. [PNG](gr00t-libero/01a_extension_maps_084_082.png) · [PDF](gr00t-libero/01a_extension_maps_084_082.pdf)
- Th 0.80·0.78의 레이어·단계별 재사용 맵. [PNG](gr00t-libero/01b_extension_maps_080_078.png) · [PDF](gr00t-libero/01b_extension_maps_080_078.pdf)
- 11개 임계값의 단계별 attention·MLP 재사용률. [PNG](gr00t-libero/02_branch_reuse.png) · [PDF](gr00t-libero/02_branch_reuse.pdf)
- 12개 조건의 정책 호출 P50·P90과 P50 속도비. [PNG](gr00t-libero/03_policy_latency.png) · [PDF](gr00t-libero/03_policy_latency.pdf)
- 전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수. [PNG](gr00t-libero/04_success_and_transitions.png) · [PDF](gr00t-libero/04_success_and_transitions.pdf)
- 태스크·스위트별 성공 횟수. [PNG](gr00t-libero/05_success_by_task.png) · [PDF](gr00t-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](gr00t-libero/06_latency_success.png) · [PDF](gr00t-libero/06_latency_success.pdf)

태스크 그림의 셀 숫자는 성공 횟수다. 각 태스크의 분모는 10이며 Spatial 전체는 100, LIBERO-10 세 태스크 전체는 30이다. 같은 행에서 dense 대비 성공 수의 방향을 색으로 표시했다. [렌더링·범례 검증](coco-validation.json)
