# Xiaomi-Robotics-1 · RoboCasa 24

[전체 플롯 PDF](plots.pdf) · [조건별 지표 CSV](metrics.csv) · [태스크별 CSV](task_metrics.csv)

- E2E 추론 지연시간과 기준 대비 배속 · [PNG](01_e2e_latency.png) · [PDF](01_e2e_latency.pdf)
- 성공률과 동일 초기 상태에서 바뀐 결과 · [PNG](02_success_rate.png) · [PDF](02_success_rate.pdf)
- E2E 지연시간과 성공률의 관계 · [PNG](03_latency_success_tradeoff.png) · [PDF](03_latency_success_tradeoff.pdf)
- 태스크별 성공 건수와 지연시간 배속 · [PNG](04_task_breakdown.png) · [PDF](04_task_breakdown.pdf)
- 예상 expert MAC과 실측 지연시간 절감 · [PNG](05_expert_compute_latency.png) · [PDF](05_expert_compute_latency.pdf)
- 검증 관측에서의 액션 오차 · [PNG](06_heldout_action_error.png) · [PDF](06_heldout_action_error.pdf)
- 10-step M40 실제 재사용 맵 · [PNG](07_m40_reuse_map.png) · [PDF](07_m40_reuse_map.pdf) · [셀 CSV](07_m40_reuse_map.csv)
- 모델 기본 스텝으로 다시 보정한 M40 맵 · [PNG](08_native_m40_reuse_map.png) · [PDF](08_native_m40_reuse_map.pdf) · [셀 CSV](08_native_m40_reuse_map.csv)
- 모델 기본 스텝 대비 지연시간과 성공률 · [PNG](09_native_baseline.png) · [PDF](09_native_baseline.pdf)

## 측정 기준

- S10이 주요 비교 기준이다. 24개 태스크에서 태스크당 시드 0으로 한 에피소드를 평가했다. 지연시간은 별도의 시드 101 저장 관측을 사용했다.
- E2E는 RTX 5090 배치 1, 태스크·조건당 2회 추론에서 측정했다. 카메라 crop·processor·장치 전송·모델·액션 디코딩을 포함한 정책 호출을 측정했다. 시뮬레이터는 제외했다.
- 조건별 CSV의 rate와 delta는 각각 성공률(%)과 S10 대비 차이(%p)다. p90은 관측값의 90번째 백분위, paired_p는 양측 exact McNemar 원값이다.
- [조건별 지표](metrics.csv) · [태스크별 지표](task_metrics.csv) · [짝지은 에피소드 비교](../paired_results.csv)
