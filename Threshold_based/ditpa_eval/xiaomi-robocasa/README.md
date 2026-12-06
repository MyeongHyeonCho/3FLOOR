# Xiaomi-Robotics-1 · RoboCasa24 4-step 비교

Jetson Thor의 120W 고정 클록에서 RoboCasa24 seed 0 관측을 다섯 개 뽑았다. 두 조건에 같은 관측과 노이즈 시드 42를 사용해 관측당 3회 교차 추론했다. 조건당 워밍업 3회를 제외하고 원시 관측 전처리부터 CPU 액션 반환과 CUDA 동기화까지 30호출을 측정했다.

| 조건 | 실제 denoising 횟수 | 호출 수 | E2E P50 |
|---|---:|---:|---:|
| Dense | 5 | 15 | 299.40 ms |
| DiTPA 비교 조건 | 4 | 15 | 264.40 ms |

- **관측** · CoffeeSetupMug, PnPCounterToSink, OpenSingleDoor, CoffeeServeMug, OpenDoubleDoor. 태스크 추출 시드는 20261206이다.
- **검증** · 모델의 `num_steps`를 5와 4로 설정했다. 별도의 검증 호출에서 DiT가 각각 5회와 4회 실행됐고, 두 조건에서 각 스텝의 attention·MLP를 모두 계산했다. 저장된 관측·노이즈 시드·Dense 액션 해시, 조건별 반복 액션 해시, 고정 GPU·EMC·CPU 클록 각각 1,386·4,266·2,601 MHz를 확인했다.
- **슬라이드** · 기존 24개 관측으로 측정한 Naive P50 290.86 ms를 기준으로 0.909를 표시한다. 같은 5개 관측에서 측정한 Dense 대비 배속은 1.132배다. 성공률 73.7%는 사용자 지정값이다. [비교 그림과 출처](../../summary/ditpa_comparison/)

[조건별 집계](summary.csv) · [호출별 원자료와 검증](replay.json) · [재현 방법](../reproduction/)
