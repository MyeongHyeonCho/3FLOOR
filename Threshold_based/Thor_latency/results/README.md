# Jetson Thor threshold-based latency 결과

| 벤치마크 | 모델 | 정식 조건 | 조건당 표본 |
|---|---|---:|---:|
| LIBERO | [π0.5](../../5090/thor_latency_libero/models/pi-libero/) | Dense + 11 Th | 13 |
| LIBERO | [GR00T N1.6](../../5090/thor_latency_libero/models/gr00t-libero/) | Dense + 11 Th | 13 |
| RoboCasa24 | [GR00T N1.6](../../5090/thor_latency_robocasa24/models/gr00t-robocasa/) | Dense + 9 Th | 24 |
| RoboCasa24 | [Xiaomi-Robotics-1](../../5090/thor_latency_robocasa24/models/xiaomi-robocasa/) | Dense + 11 Th | 24 |

각 모델 페이지에 실측 지연과 성공률, 그래프 PNG/PDF, 원자료, 고정 맵과 SHA-256을 제공한다.
맵 그림의 칸은 denoising 스텝·레이어·attention/MLP에 해당한다.
임계값 사이의 변경 그림은 앞 조건 대비 새로 재사용하거나 다시 계산하는 칸을 표시한다.
네 모델·벤치마크의 인접 Th 변화 38쌍 중 37쌍에서 기존 재사용 셀 일부가 다시 계산에 들어갔다.

- [기존 LIBERO 결과와 환경 로그](../../5090/thor_latency_libero/)
- [RoboCasa24 실행 이력과 환경 로그](../../5090/thor_latency_robocasa24/)
- [그림 생성 스크립트](reproduction/)
