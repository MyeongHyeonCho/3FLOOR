# Jetson Thor 실험 아카이브

2026년 12월 26일 기준으로 작업 폴더의 이름과 상대 경로를 보존했다. [snapshot](snapshot/)에 있는 실행 코드, 입력, 로그, 원시 측정, 보고서, 그림은 원본 바이트로 확인할 수 있다. 모델과 외부 소스 복원에는 [버전·해시 목록과 복원 도구](restore/)를 사용한다.

## 어디서 시작할까

| 원래 작업 폴더 | 내용 | 산출 과정 |
|---|---|---|
| [3FLOOR](snapshot/3FLOOR/) | 최초 패키지와 12월 5일의 π0.5, GR00T N1.7 실험 582개 파일 | [맵 선택과 지연 측정](provenance/libero-and-pilots.md) |
| [3floor-thor](snapshot/3floor-thor/) | 12월 6일 LIBERO 임계값 평가, 클록 고정, DiTPA, 배포 자료 1,101개 | [LIBERO 실험](provenance/libero-and-pilots.md) |
| [3floor-thor-robocasa](snapshot/3floor-thor-robocasa/) | 12월 6일 RoboCasa24 평가, 시드, 스크립트, 클록과 지연 기록 1,528개 | [RoboCasa24 실험](provenance/robocasa24.md) |
| [deeplearning_cse](snapshot/deeplearning_cse/final_project/) | 10월의 기본 모델 지연 분해, 관측 변환 코드, 실측 기록 189개 | [프로파일링과 환경](provenance/profiling.md) |
| [3floor-thor-publication](snapshot/3floor-thor-publication/) | 결과 선별, 그림 생성, 슬라이드와 검증 작업 파일 325개 | [배포 코드](snapshot/3floor-thor-publication/stage.py) · [정리된 결과](../Threshold_based/summary/) |

집계 단위는 경로이며 파일로 연결되는 링크도 포함한다. 동일한 원자료가 여러 실행 폴더에 남은 경우가 있다. 데이터셋별 표본 수를 구할 때는 다음 표의 실행 경계를 사용한다.

## 데이터가 만들어진 순서

### 1. 기본 모델과 민감도 맵

- **기본 모델**의 고정 RGB 입력으로 π0.5와 GR00T N1.7의 레이어별 시간을 계측했다. [실행 코드](snapshot/deeplearning_cse/final_project/scripts/profile_model.py) · [오프라인 보고서 원본](snapshot/deeplearning_cse/final_project/reports/index.html) · [그림](snapshot/deeplearning_cse/final_project/plots/)
- **π0.5**는 Hinton에서 수집한 LIBERO 호출 20개로 단일 칸의 재사용이 최종 action에 미치는 영향을 측정했다. 연속 재사용을 최대 2회로 제한하는 동적 계획법으로 M_40의 360칸 중 142칸을 선택했다. Thor는 저장된 관측을 재생해 지연을 측정했다. [맵 생성 코드](snapshot/3FLOOR/3FLOOR/analyze.py) · [에피소드 로그](snapshot/3FLOOR/3FLOOR/results/stage3/) · [지연 원자료](snapshot/3FLOOR/thor-e2e-20261205/latency-expert.json) · [성공률 그림](snapshot/3FLOOR/thor-e2e-20261205/success-rate/)
- **GR00T N1.7**의 RoboCasa BC2 맵은 3개 초기 관측에서 128개 후보를 한 칸씩 바꿔 최종 action MSE를 재고, 예상 절감 MAC당 평균 MSE가 낮은 순으로 95칸을 선택했다. 24개 태스크의 별도 초기 관측은 지연 측정에 쓰였고, 폐루프는 4쌍이었다. [캘리브레이션](snapshot/3FLOOR/gr00t-n17-thor-20261205/benchmark.py) · [입력](snapshot/3FLOOR/gr00t-n17-thor-20261205/inputs/) · [맵과 점수](snapshot/3FLOOR/gr00t-n17-thor-20261205/results/robocasa_24.json) · [맵 그림](snapshot/3FLOOR/gr00t-n17-thor-20261205/plots/robocasa/dit-reuse-map.png) · [폐루프 기록](snapshot/3FLOOR/gr00t-n17-thor-20261205/plots/success-rate/paired-tasks.csv)

### 2. 코사인 임계값과 지연 재측정

| 실행 | 관측과 표본 | 원본 |
|---|---|---|
| LIBERO 폐루프 | π0.5와 GR00T N1.6, 모델별 13개 태스크 × 12조건, init 0. 총 312회 | [요약](snapshot/3floor-thor/runs/thor-libero-init0-20261206-121913/summary.csv) · [검증](snapshot/3floor-thor/runs/thor-libero-init0-20261206-121913/verification.json) |
| LIBERO 고정 클록 | Dense 첫 관측을 조건당 39회 재생. E2E와 구간별 계측 각각 936회 | [측정과 그림](snapshot/3floor-thor/runs/thor-libero-fixed-recheck-20261206-205003/) |
| RoboCasa24 폐루프 | GR00T N1.6 240회와 Xiaomi 288회. 시드 0에서 총 528회. 1차 432건을 포함하며 초기 RGB 해시 불일치 10건을 기록했다. | [1차](snapshot/3floor-thor-robocasa/runs/robocasa-extended-seed0-20261206-135116/) · [최종 표](snapshot/3floor-thor-robocasa/runs/robocasa-round2-seed0-20261206-180253/summary.csv) · [검증](snapshot/3floor-thor-robocasa/runs/robocasa-round2-seed0-20261206-180253/verification.json) |
| RoboCasa24 고정 클록 | 22조건 × 24개 입력 × 3회. E2E와 구간별 계측 각각 1,584회 | [측정과 그림](snapshot/3floor-thor-robocasa/runs/robocasa-fixed-recheck-20261206-195935/) |

지연 재측정은 저장한 Dense 관측을 사용한다. 성공률의 분모는 폐루프 실행 횟수다. DiTPA 비교는 별도 5개 태스크의 지연을 사용했다. 성공률 판독값과 슬라이드용 지정값의 출처는 기존 비교 문서에 있다. [LIBERO](snapshot/3floor-thor/runs/ditpa-libero-long-20261206-212519/summary.csv) · [GR00T RoboCasa](snapshot/3floor-thor-robocasa/runs/ditpa-gr00t-robocasa24-20261206/summary.csv) · [Xiaomi RoboCasa](snapshot/3floor-thor-robocasa/runs/ditpa-xiaomi-robocasa24-20261206/summary.csv) · [비교 문서](../Threshold_based/summary/)

### 3. 배포와 검증

배포용 도표와 표는 [그림 생성 코드](snapshot/3floor-thor-publication/plot_interleaved.py), [요약 생성 코드](snapshot/3floor-thor-publication/write_threshold_summary.py), [검증 코드](snapshot/3floor-thor-publication/verify_stage.py)를 통해 정리했다. 실행 경로와 초기 실패·재시도 기록도 원본에 포함된다. 실험이 끝난 시점의 상태는 각 실행의 검증 JSON과 요약 CSV에서 확인할 수 있다.

저장된 3,725개 경로를 로컬에서 검증하려면 저장소 루트에서 `python3 Thor_archive/restore/restore.py`를 실행한다. [보관 범위와 복원 절차](restore/) · [디렉터리별 수량](restore/inventory.json) · [전체 경로·해시 목록](restore/inventory.tsv.gz)
