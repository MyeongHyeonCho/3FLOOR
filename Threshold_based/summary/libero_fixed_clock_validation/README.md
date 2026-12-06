# Jetson Thor · LIBERO 고정 클록 검증

원본 실행 ID는 `thor-libero-fixed-recheck-20261206-205003`이다. 각 모델에서 13개 Dense 관측을 Dense 및 11 Th에 대해 3회씩 재생했다. E2E와 VLM·Action CUDA 이벤트 계측은 각 936호출이다.

- [호출·입력·시드·액션 검증](verification-latency.json)
- [클록 설정과 주기 표본 검증](clock-verification.json)
- [클록·열·환경 로그 아카이브](telemetry.tar.gz)
- [원본과 공개 파일 SHA-256](provenance.json)
