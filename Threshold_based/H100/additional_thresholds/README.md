# H100 RoboCasa Kitchen 24 추가 cosine threshold 맵

기존 dense 코사인 프로파일을 모델당 48개씩 사용해 8개 맵을 생성했습니다. 각 분기에서 마지막 실제 계산 스텝과 현재 스텝의 에피소드 균등 가중 경험적 P10을 비교합니다. 기존 8개 맵과 dense 성공률 평가의 기준 커밋은 `f1ddc401a98c5bc8b90855e26cd4b1218d836bce`입니다. [기존 성공률 자료](../success_rate/) · [H100 부트스트랩](../bootstrap/)

| 모델 | 추가 Th 순서 | 재사용 셀 |
| --- | --- | --- |
| GR00T N1.6 | 0.92 · 0.90 · 0.88 · 0.86 | 111 · 126 · 129 · 137 / 256 |
| Xiaomi-Robotics-1 | 0.86 · 0.84 · 0.82 · 0.80 | 135 · 144 · 151 · 162 / 360 |

[맵 SHA-256](map-verification.json)과 [교대 실행 순서](additional-schedule.json)를 확인할 수 있습니다. 추가 H100 성공률 평가의 계획은 24개 태스크 × 시드 0–9 × 새 조건 8개로 1,920회입니다. [전체 계획](plan.json) · [재현 기록](extension-provenance.json)
