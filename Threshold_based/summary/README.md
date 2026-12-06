# Threshold-based reuse 총정리

요청한 기준 커밋의 Dense·Th 평가와 완료된 Thor 고정 클록 재측정을 바탕으로 네 모델·벤치마크의 성공률, P50 지연·배속, 재사용 맵을 모았다. [기준 커밋](https://github.com/MyeongHyeonCho/3FLOOR/tree/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based)

| 모델·벤치마크 | 비교 조건 | 주요 성공 평가 | Dense → 최저 Th 성공 | Thor E2E P50 Dense → 최저 Th |
|---|---|---|---:|---:|
| [π0.5 · LIBERO](pi-libero/) | Dense + 11 Th | RTX 5090 · 조건당 130회 | 125/130 (96.2%) → 124/130 (95.4%) | 404.4 → 281.9 ms |
| [GR00T N1.6 · LIBERO](gr00t-libero/) | Dense + 11 Th | RTX 5090 · 조건당 130회 | 125/130 (96.2%) → 129/130 (99.2%) | 248.0 → 183.4 ms |
| [GR00T N1.6 · RoboCasa24](gr00t-robocasa/) | Dense + 9 Th | H100 · 조건당 240회 | 156/240 (65.0%) → 144/240 (60.0%) | 199.0 → 136.3 ms |
| [Xiaomi-Robotics-1 · RoboCasa24](xiaomi-robocasa/) | Dense + 11 Th | H100 · 조건당 240회 | 179/240 (74.6%) → 175/240 (72.9%) | 290.9 → 221.0 ms |

## 측정 범위

- **LIBERO 성공률**은 RTX 5090에서 13개 태스크 × 초기 상태 10개, Thor에서 같은 13개 태스크의 init 0을 평가했다. 두 장비의 P50 지연 그래프를 각각 제공한다.
- **RoboCasa24 성공률**은 H100에서 24개 태스크 × 시드 0–9, Thor에서 같은 24개 태스크의 시드 0을 평가했다. 대표 지연은 Thor 고정 클록의 24개 입력 × 3회 재생이며, 성공률 분모와 지연 표본 수는 각각 표시한다.
- **재사용 맵**은 5090·H100 공개 원본과 Thor 적용본의 SHA-256을 대조한 42개다. 그림은 CoCo v1.6으로 생성했고 지연과 배속은 P50을 사용한다.
- 후속 RoboCasa24 Th는 GR00T 0.74·0.70, Xiaomi 0.68·0.64다. [3차 추가 맵과 실행 계획](../H100/additional_thresholds/round3/)

[원본 지연 CSV 출처와 SHA-256](latency-sources.json) · [Thor 고정 클록 검증](fixed_clock_validation/) · [그림 재현](reproduction/) · [전체 파일 SHA-256](SHA256SUMS)
