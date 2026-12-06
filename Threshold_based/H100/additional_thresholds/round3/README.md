# H100 RoboCasa Kitchen 24 세 번째 추가 임계값 맵

기존 dense 프로파일을 모델당 48개씩 사용했습니다. 각 분기의 마지막 계산 스텝과 현재 스텝을 비교하는 에피소드 균등 가중 경험적 P10으로 네 맵을 생성했습니다. Thor에서 하나의 고정 입력을 사용할 수 있도록 앞서 공개한 추가 맵 12개도 포함합니다. [기존 기본 맵과 성공률](../../success_rate/) · [직전 추가 맵](../round2/)

| 모델 | 새 임계값 | 재사용 셀 |
| --- | --- | --- |
| GR00T N1.6 | 0.74 · 0.70 | 166 · 172 / 256 |
| Xiaomi-Robotics-1 | 0.68 · 0.64 | 191 · 198 / 360 |

세 번째 H100 추가 평가는 GR00T 0.74 → Xiaomi 0.68 → GR00T 0.70 → Xiaomi 0.64 순서로 각 조건에서 24개 태스크와 시드 0–9를 평가합니다. 총 960회입니다.

[전체 계획](plan.json) · [누적 교대 순서](additional-schedule.json) · [맵 검증값](map-verification.json) · [재현 기록](extension-provenance.json)
