# `3floor-thor-robocasa` · RoboCasa Kitchen 24

2026년 12월 6일 Jetson Thor에서 GR00T N1.6과 Xiaomi-Robotics-1의 코사인 임계값별 재사용 맵을 평가했다. 아래 경로는 원래 작업 디렉터리를 기준으로 한다. 루트 `README.md`는 H100용 어댑터의 설명서다. Thor의 실제 명령과 패키지 정보는 `runs/robocasa-round2-seed0-20261206-180253/`의 `provenance/RoboCasa24.md`, `scripts/`, `code/`, `logs/`에 있다.

## 산출 과정과 읽는 순서

1. `robocasa24.json`에서 PandaOmron 24개 태스크와 태스크별 시간 한도를 읽었다. `references/`에는 기존 8개 맵과 두 차례 추가한 12개 맵의 근거가 있다. 맵 보정에는 태스크별 시드 100과 101을 사용했고 Thor의 폐루프 평가는 태스크마다 시드 0을 한 번씩 사용했다. [기준 자료](https://github.com/MyeongHyeonCho/3FLOOR/tree/f1ddc401a98c5bc8b90855e26cd4b1218d836bce/Threshold_based/H100) · [1차 추가](https://github.com/MyeongHyeonCho/3FLOOR/tree/e88533ba7838cc3426ce7cd52fcd6b12ebb6d432/Threshold_based/H100/additional_thresholds) · [2차 추가](https://github.com/MyeongHyeonCho/3FLOOR/tree/653b1dfe5272f9d7570c3b81624e0fc8c929dbc0/Threshold_based/H100/additional_thresholds/round2)
2. `runs/robocasa-extended-seed0-20261206-135116/`의 18개 조건에서 432회 실행했다. `runs/robocasa-round2-seed0-20261206-180253/`는 이 432건과 Dense 관측 48건을 이어받아 96회를 추가했다. 최종 폐루프 결과는 GR00T 10개 조건 240건과 Xiaomi 12개 조건 288건을 합해 **528건**이다. 두 디렉터리의 수치를 합산하면 중복이 생긴다. `summary.csv`와 `verification.json`에 초기 RGB 해시 불일치 10건을 기록했다. 모델별 `eval/`에 결과, `maps/`에 맵, `latency_inputs/`에 Dense 관측 NPZ가 있다.
3. `runs/robocasa-fixed-recheck-20261206-195935/`에서는 120 W 모드로 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz를 고정했다. 22개 조건에서 각각 관측 24개를 세 번 재생해 E2E 시간과 CUDA 이벤트 계측 시간을 별도 패스에서 1,584회씩 측정했다. `summary.csv`, `component_by_step.csv`, `figures/`, `verification-latency.json`에서 확인할 수 있다. 이 재측정으로 추가한 폐루프 에피소드는 0건이다.
4. `runs/ditpa-{gr00t,xiaomi}-robocasa24-20261206/`는 모델마다 5개 태스크를 3회씩 재생한 별도 비교다. GR00T는 0단계 출력을 1·2단계에서 재사용했다. Xiaomi는 denoising 단계를 5회에서 4회로 줄였다.

## 복원 및 검증

- `sources.json`에 외부 소스 6개의 URL·커밋, 체크포인트의 파일별 바이트와 SHA-256이 있다. 비어 있는 외부 소스 경로에서 `python3 prepare_sources.py`를 실행하면 소스를 받아 `patches/gr00t-n16-paired-noise.patch`를 적용한다. `python3 prepare_sources.py --verify`로 확인한다. `sha256sum -c SHA256SUMS`는 어댑터 패키지 25개 파일을 검사한다.
- `provenance/RoboCasa24.md`의 `snapshot_download` 예제로 `sources.json`에 명시한 리비전과 경로에 체크포인트를 받고 `python3 verify_checkpoints.py`로 25개 파일을 확인한다. [GR00T N1.6 스냅숏](https://huggingface.co/nvidia/GR00T-N1.6-3B/tree/d0814e7ecb19202e7c8468b46098b0b7ef3a6d61) · [Xiaomi 스냅숏](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa/tree/82b7c2210c1a39fca4a87e681cffbbed134ccde0)
- 기기별 실행 환경은 `logs/{gr,xr,sim}-packages.txt`와 Thor 실행 문서를 기준으로 구성한다. GR00T는 `3floor-thor/groot/n16/upstream/.venv`를 공유했고 Xiaomi는 `env-xr`, 시뮬레이터는 `env-robocasa`, 그림은 `env-plot`을 사용했다. 원래의 `scripts/env.sh`, `source-run.txt`, `active-run`에는 호스트 절대 경로가 있어 복원 위치에 맞춰야 한다.
- 공유 Kitchen 메시·텍스처는 첫 실행 `runs/robocasa-extended-seed0-20261206-135116/`의 `provenance/prior-robocasa-public-asset-archives.json`에 기록한 네 아카이브의 URL과 SHA-256으로 복원한다. `provenance/link_robocasa_assets.py`와 `robocasa-kitchen-assets.json`에서 각 시뮬레이터의 링크 구성을 확인한다. 두 checkout의 원래 XML을 유지하고 압축을 푼 에셋 위치로 링크를 맞춘다.
- 보관 직전 검증에서 6개 소스 리비전, 두 체크포인트와 어댑터의 파일별 해시가 일치했다. 첫 실행과 2차 실행은 각 실행 디렉터리에서 `sha256sum -c provenance/result-files.sha256`로 550개와 734개 항목을, 고정 클록 실행은 `sha256sum -c result-files.sha256`로 63개 항목을 확인했다.
