# RTX 5090 · LIBERO 코사인 임계값 확장

Dense와 코사인 임계값 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86을 비교한다. 새 임계값 0.88과 0.86도 원래 26개 프로파일 에피소드의 동일한 호출과 에피소드 가중 P10으로 고정 맵을 구성했다.

조건마다 같은 13개 태스크에서 초기 상태 10개씩 총 130회를 평가한다. 성공·실패 전환은 dense와 동일한 태스크·초기 상태에서 짝지어 집계했다. GPU 지연시간은 독립 실행에서 각 에피소드의 첫 dense 관측을 한 번씩 재생하고, 세 번의 워밍업을 제외한 정책 호출 130개의 P50과 P90을 계산했다. 속도비는 dense P50을 해당 조건 P50으로 나눈 값이다.

두 모델의 성공률·P50·P90 비교. [PNG](00_eight_condition_overview.png) · [PDF](00_eight_condition_overview.pdf) · [전체 수치 CSV](eight_condition_results.csv)

## π0.5 · 10단계

- 새 두 임계값의 레이어·단계·분기 재사용 결정. [PNG](pi-libero/01_extension_maps.png) · [PDF](pi-libero/01_extension_maps.pdf)
- 일곱 임계값의 단계별 attention·MLP 재사용률. [PNG](pi-libero/02_branch_reuse.png) · [PDF](pi-libero/02_branch_reuse.pdf)
- 여덟 조건의 정책 호출 P50·P90과 P50 속도비. [PNG](pi-libero/03_policy_latency.png) · [PDF](pi-libero/03_policy_latency.pdf)
- 전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수. [PNG](pi-libero/04_success_and_transitions.png) · [PDF](pi-libero/04_success_and_transitions.pdf)
- 태스크와 LIBERO 스위트별 성공률. [PNG](pi-libero/05_success_by_task.png) · [PDF](pi-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](pi-libero/06_latency_success.png) · [PDF](pi-libero/06_latency_success.pdf)

## GR00T N1.6 · 4단계

- 새 두 임계값의 레이어·단계·분기 재사용 결정. [PNG](gr00t-libero/01_extension_maps.png) · [PDF](gr00t-libero/01_extension_maps.pdf)
- 일곱 임계값의 단계별 attention·MLP 재사용률. [PNG](gr00t-libero/02_branch_reuse.png) · [PDF](gr00t-libero/02_branch_reuse.pdf)
- 여덟 조건의 정책 호출 P50·P90과 P50 속도비. [PNG](gr00t-libero/03_policy_latency.png) · [PDF](gr00t-libero/03_policy_latency.pdf)
- 전체 성공률과 dense 대비 짝지은 에피소드의 성공·실패 전환 수. [PNG](gr00t-libero/04_success_and_transitions.png) · [PDF](gr00t-libero/04_success_and_transitions.pdf)
- 태스크와 LIBERO 스위트별 성공률. [PNG](gr00t-libero/05_success_by_task.png) · [PDF](gr00t-libero/05_success_by_task.pdf)
- P50 정책 지연시간과 전체 성공률. [PNG](gr00t-libero/06_latency_success.png) · [PDF](gr00t-libero/06_latency_success.pdf)

분기 재사용률의 All은 항상 계산하는 첫 단계를 포함한다. 태스크별 성공률의 All은 해당 스위트 전체를 뜻한다. 0.90은 흰 빗금 막대·빈 육각형, 0.88은 빨간 격자 막대·별, 0.86은 노란 점무늬 막대·십자로 표시했다. [CoCo v1.6 검증 기록](coco-validation.json)
