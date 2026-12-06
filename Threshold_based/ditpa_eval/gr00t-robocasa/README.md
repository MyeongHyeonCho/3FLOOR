# GR00T N1.6 · RoboCasa24 DiTPA

Jetson Thor에서 RoboCasa24의 Dense seed 0 관측 5개를 조건당 3회 재생했다. 워밍업 3회씩을 제외한 30호출에 대해 원시 관측 전처리부터 CPU 액션 반환 및 CUDA 동기화까지 측정했다.

| 조건 | 스텝별 계산 | 호출 수 | E2E P50 |
|---|---|---:|---:|
| Dense | 0·1·2·3에서 attention·MLP 계산 | 15 | 197.28 ms |
| DiTPA | 0·3에서 attention·MLP 계산, 1·2에서 스텝 0의 결과 재사용 | 15 | 147.98 ms |

- **관측** · PnPCounterToCab, OpenSingleDoor, OpenDrawer, TurnOnStove, CoffeePressButton. 모든 조건에서 동일한 관측과 노이즈 시드를 사용했다.
- **검증** · 스케줄러 업데이트는 두 조건에서 4회였다. DiTPA 호출에 128개 attention·MLP 출력이 재사용됐다. 기존 Dense 액션 해시와의 일치, 조건 내 반복 액션 해시의 일치, GPU·EMC·CPU 활성 클록 각각 1,386·4,266·2,601 MHz를 확인했다.
- **슬라이드** · DiTPA P50을 기존 24개 관측의 Naive P50 199.03 ms로 나눠 0.7435로 표시한다. 5개 관측에서 짝지은 Dense 대비 배속은 1.333배다. 성공률 63.3%는 사용자 지정값이다. [비교 그림과 출처](../../summary/ditpa_comparison/)

[조건별 집계](summary.csv) · [원자료와 관측·시드·클록 검증](replay.json) · [재현 방법](../reproduction/#gr00t-n16--robocasa24)
