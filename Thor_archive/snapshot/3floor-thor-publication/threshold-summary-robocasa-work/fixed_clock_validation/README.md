# Jetson Thor · RoboCasa24 고정 클록 검증

원본 실행 ID는 `robocasa-fixed-recheck-20261206-195935`이다. 120W 모드에서 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz로 고정했다. 모델별로 24개 Dense 관측을 조건별 3번 교차 재생했다. 계측 없는 정책 E2E와 VLM·DiT 이벤트를 포함한 패스는 각각 1,584호출이다.

- [호출·입력·시드·액션 해시 검증](verification-latency.json)
- [클록 설정과 실측 검증](clock-verification.json)
- [주기 표본 및 호스트 환경 로그](telemetry.tar.gz)
- [원본과 공개 파일 SHA-256](provenance.json)
