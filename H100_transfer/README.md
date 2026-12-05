# 3FLOOR 실험 결과 이전 자료

π0.5의 원본 분석, GR00T N1.6과 Xiaomi-Robotics-1에 적용한 M40 실험의 측정 데이터, 기본 denoising 스텝에서 얻은 코사인 파일럿을 모았다. 새 H100 계산 결과는 별도 경로에 기록한다. [M40 전체 플롯](../M40_results/) · [H100 실행 환경과 부트스트랩](../Threshold_based/H100/bootstrap/) · [진행 중인 RTX 5090 임계값 실험](../Threshold_based/5090/)

| 모델·벤치마크 | 완료한 폐루프 평가 | 재사용 맵·보정 | 지연시간 |
| --- | --- | --- | --- |
| π0.5 · LIBERO 원본 | [원본 아카이브와 파일 검증값](source_archive.md) | [분석](reference.ko.md) | [원본 측정 절차와 기록 범위](reference.ko.md) |
| GR00T N1.6 · LIBERO | [6조건 × 160개, 총 960개 에피소드](groot/n16/results/libero/) | [맵·민감도·검증 관측](groot/n16/results/calibration/) | [실측 샘플](groot/n16/results/latency_brief.json) |
| GR00T N1.6 · RoboCasa Kitchen 24 | [6조건 × 24개, 총 144개 에피소드](groot16-robocasa/results/episodes.jsonl) | [보정과 맵](groot16-robocasa/results/calibration/) · [검증](groot16-robocasa/results/heldout.json) | [실측 샘플](groot16-robocasa/results/latency_brief.json) |
| Xiaomi-Robotics-1 · RoboCasa Kitchen 24 | [6조건 × 24개, 총 144개 원본 에피소드 JSON](xiaomi/runs/eval/) | [맵·민감도·검증](xiaomi/maps/) | [실측 샘플](xiaomi/results/latency_brief.json) |

M40에는 같은 초기 상태의 성공·실패 비교, 카메라 및 런타임에 관한 조건이 함께 기록되어 있다. π0.5 원본의 Thor 지연시간은 미측정이다. [실험 보고서](report.ko.md) · [짝지은 성공 변화](paired_results.csv) · [모델·체크포인트](checkpoint-sources.ko.md) · [폐루프 결과 파일과 표본 수](inventory.json)

## 코사인 파일럿

세 모델·네 조합에서 실제 에피소드를 한 번씩 실행했다. 아래 CSV에는 정책 호출·레이어·분기·두 denoising 스텝의 원본 유사도가 들어 있다. [파일럿 보고서](cosine-pilot/report.ko.md) · [간격별 통계](cosine-pilot/cosine_by_branch_and_gap.csv) · [임계값별 후보 요약](cosine-pilot/threshold_screen.csv)

| 모델·벤치마크 | 스텝 | 정책 호출 | 원본 코사인 수 |
| --- | ---: | ---: | ---: |
| π0.5 · LIBERO | 10 | 9 | [14,580](cosine-pilot/pi05-libero/samples.csv) |
| GR00T N1.6 · LIBERO | 4 | 8 | [3,072](cosine-pilot/groot-libero/samples.csv) |
| GR00T N1.6 · RoboCasa | 4 | 33 | [12,672](cosine-pilot/groot-kitchen/samples.csv) |
| Xiaomi-Robotics-1 · RoboCasa | 5 | 22 | [15,840](cosine-pilot/xiaomi-kitchen/samples.csv) |

## 재현 자료와 파일 검증

- 생략한 원본 카메라·상태 입력 파일은 크기와 SHA-256으로 식별할 수 있다. 기기나 렌더러가 바뀌면 재생성된 이미지 해시가 달라질 수 있다. [입력 재현과 범위](INPUTS.md) · [관측 다이제스트](observation_digests.json) · [공개 소스 리비전](upstream-revisions.json)
- N1.7의 두 초기 진단 에피소드 이후 GR00T 실험 버전을 N1.6으로 변경했다. N1.7 진단은 표의 완료 수에 포함되지 않는다. [중단된 진단 기록](superseded/n17/status.json) · [두 에피소드](superseded/n17/libero_spatial_base10_episodes.jsonl)
- 이 디렉터리에서 `sha256sum -c SHA256SUMS`를 실행하면 배포된 파일을 검증할 수 있다. [파일별 크기·SHA-256](manifest.json) · [검증 목록](SHA256SUMS)
