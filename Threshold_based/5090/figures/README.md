# RTX 5090 · 코사인 임계값 기준 재사용

프로파일은 13개 태스크에서 태스크당 초기 상태 2개로 수집했다. 각 고정 맵은 에피소드 가중 P10과 마지막으로 계산한 단계의 출력을 비교해 만든다. 단계별 재사용 비율은 해당 분기의 재사용 레이어 수를 레이어 수로 나눈 값이다. 재사용 도표의 All은 항상 계산하는 첫 단계를 포함한 전체 단계 평균이다.

폐루프 평가는 LIBERO-Spatial 10개 태스크와 LIBERO-10의 태스크 0·8·9 각각에서 동일한 초기 상태 10개를 사용한다. 태스크 도표의 All은 스위트별로 성공한 에피소드 수를 전체 에피소드 수로 나눈 값이다. 지연시간은 다른 GPU 추론을 중지한 상태에서 각 평가 에피소드의 첫 dense 관측을 조건별로 한 번씩 재생해 측정한다. 세 번의 워밍업 후 수집한 130개 동일 관측의 정책 호출로 P50·P90을 계산한다. 속도비는 dense P50을 각 조건 P50으로 나눈 값이다.

## π0.5 · LIBERO · 10단계

- 임계값별 expert 레이어·denoising 단계의 고정 재사용 맵. [PNG](pi-libero/01_threshold_maps.png) · [PDF](pi-libero/01_threshold_maps.pdf)
- 단계별 attention·MLP 재사용 비율. [PNG](pi-libero/02_reuse_by_step.png) · [PDF](pi-libero/02_reuse_by_step.pdf)
- 정책 호출 P50·P90과 dense 대비 P50 속도비. [PNG](pi-libero/03_policy_latency.png) · [PDF](pi-libero/03_policy_latency.pdf)
- 폐루프 성공률과 동일 에피소드의 성공·실패 전환 수. [PNG](pi-libero/04_success_and_transitions.png) · [PDF](pi-libero/04_success_and_transitions.pdf)
- 태스크별 성공률과 스위트 전체 성공률. [PNG](pi-libero/05_success_by_task.png) · [PDF](pi-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](pi-libero/06_latency_success.png) · [PDF](pi-libero/06_latency_success.pdf)

## GR00T N1.6 · LIBERO · 4단계

- 임계값별 expert 레이어·denoising 단계의 고정 재사용 맵. [PNG](gr00t-libero/01_threshold_maps.png) · [PDF](gr00t-libero/01_threshold_maps.pdf)
- 단계별 attention·MLP 재사용 비율. [PNG](gr00t-libero/02_reuse_by_step.png) · [PDF](gr00t-libero/02_reuse_by_step.pdf)
- 정책 호출 P50·P90과 dense 대비 P50 속도비. [PNG](gr00t-libero/03_policy_latency.png) · [PDF](gr00t-libero/03_policy_latency.pdf)
- 폐루프 성공률과 동일 에피소드의 성공·실패 전환 수. [PNG](gr00t-libero/04_success_and_transitions.png) · [PDF](gr00t-libero/04_success_and_transitions.pdf)
- 태스크별 성공률과 스위트 전체 성공률. [PNG](gr00t-libero/05_success_by_task.png) · [PDF](gr00t-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](gr00t-libero/06_latency_success.png) · [PDF](gr00t-libero/06_latency_success.pdf)

## 프로파일 코사인 분포

두 모델의 denoising 단계 간격별 프로파일 결과. [PNG](07_calibration_cosine_by_step_gap.png) · [PDF](07_calibration_cosine_by_step_gap.pdf)

CoCo v1.6의 고정 크기 캔버스, 24 pt 글꼴과 300 dpi PNG를 사용했다. 실제 글꼴, 축 경계와 범례 여백은 [검증 기록](coco-validation.json)에 있다.
