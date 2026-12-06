# Jetson Thor · RoboCasa24 threshold-based latency

- [GR00T N1.6 · RoboCasa24](models/gr00t-robocasa/)
- [Xiaomi-Robotics-1 · RoboCasa24](models/xiaomi-robocasa/)

기존 실행 `robocasa-extended-seed0-20261206-135116`의 롤아웃 432개와 독립 지연 패스 각 432개에,
`robocasa-round2-seed0-20261206-180253`의 신규 롤아웃 96개와 패스별 96개를 추가했다.
정식 측정은 롤아웃 528개, E2E 528개, Action 528개로 검증했다. E2E 교차 재측정 936호출은 모델별 진단 디렉터리에 보관한다.

랩 환경은 Jetson Thor 120W 동적 클록이다. E2E는 저장한 관측을 로드한 후 정책 전처리부터 CPU 액션 반환까지 재며,
Action은 DiT forward의 CUDA 이벤트 시간을 GR00T 4회, Xiaomi 5회 합산했다.
초기 RGB 차이 10건은 롤아웃 검증에 기록했다. 지연 패스는 동일한 Dense 관측을 사용했다.
[환경 로그와 원본 실행 검증](environment/) · [공개 파일 SHA-256](artifact_checksums.sha256)

[고정 실행 계획서](https://github.com/MyeongHyeonCho/3FLOOR/blob/4c348da088dfae9349be6619dcd19f87359e378e/Threshold_based/Thor_latency/RoboCasa24.md) ·
[추가 H100 맵 출처](https://github.com/MyeongHyeonCho/3FLOOR/tree/653b1dfe5272f9d7570c3b81624e0fc8c929dbc0/Threshold_based/H100/additional_thresholds/round2)
