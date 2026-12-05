# 입력 관측 재현

이 이전 자료는 결과 레코드·재사용 맵·코사인 원자료와 실행 코드를 담는다. 저장했던 시뮬레이터 카메라 영상·상태 입력, Xiaomi 전처리 텐서, reset 감사에 사용한 장면 XML은 파일명·크기·SHA-256만 기록했다. GR00T 실패 분석의 축소 GIF와 액션 궤적은 롤아웃 결과다. 시뮬레이터와 렌더러 버전, 초기 상태에 따라 재생성한 영상 바이트가 달라질 수 있다. [입력 파일 확인값](observation_digests.json) · [코드 리비전](upstream-revisions.json) · [체크포인트 출처](checkpoint-sources.ko.md)

- GR00T LIBERO는 실험 전용 workspace에서 `groot/n16/run_libero.py --phase calibration --configs base10` 경로로 기준선을 실행한다. 35개 보정 롤아웃의 관측과 CPU 노이즈 시드를 저장한다. 분할 JSON이 개별 호출을 훈련·검증에 배정한다. [환경·실행 명령](groot/n16/README.md) · [분할](groot/n16/results/calibration/split.json) · [시뮬레이터](groot/n16/simulation.py)
- GR00T Kitchen은 seed 100의 태스크 초기 관측으로 보정하고 seed 101의 24개 초기 관측으로 검증한다. 샘플 생성 함수가 상태와 카메라 입력을 생성한다. [샘플러](groot16-robocasa/sim_worker.py) · [실행기](groot16-robocasa/run.py) · [검증 데이터](groot16-robocasa/results/heldout.json)
- Xiaomi의 Kitchen 보정은 `xiaomi/run_sim.py --calibration` 경로로 태스크 5개·seed 100의 정책 호출을 수집한다. 각 태스크의 4개 호출을 피팅하고 나머지 1개로 검증한다. 일반 평가 시드는 0이다. [보정 실행](xiaomi/request_calibration.py) · [보정 계산](xiaomi/calibrate.py) · [검증 기록](xiaomi/maps/heldout_replay.json)
- 코사인 파일럿은 전층·전스텝을 실제로 계산한 정책에서 각 분기 출력을 평탄화한 후 같은 분기의 스텝 쌍별 코사인을 FP32로 기록했다. 메타데이터는 모델과 태스크, 시드 및 호출 수를 지정한다. [파일럿 기록](cosine-pilot/report.ko.md)

스크립트의 실행 경로와 가중치 경로는 원래 실험 서버를 기준으로 한다. H100에서 실행할 때 모델 가중치와 호환되는 환경·시뮬레이터를 준비하고 작업 경로를 설정한다. [H100 부트스트랩](../Threshold_based/H100/bootstrap/)
