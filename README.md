# 3FLOOR

π0.5, GR00T, Xiaomi-Robotics-1에서 denoising 단계 사이에 attention과 MLP 출력을 재사용하는 실험이다. 성공률과 Jetson Thor 추론 시간을 함께 비교하려면 [임계값별 결과와 그림](Threshold_based/summary/)부터 보면 된다.

## 실험별 자료

| 확인할 내용 | 보고서와 원자료 |
|---|---|
| π0.5의 칸별 민감도, 고정 맵과 폐루프 성공률 | [초기 실험 보고서](Thor_archive/snapshot/3FLOOR/3FLOOR/SUMMARY.md) · [M_40 맵](Thor_archive/snapshot/3FLOOR/3FLOOR/thor/maps/M_40.json) · [초기 패키지](3FLOOR.tar.gz) |
| 모델과 태스크별 MAC 절감 목표 40% 실험 | [M40 결과](M40_results/) · [H100 이관 기록](H100_transfer/) |
| Denoising 단계별 유사도와 코사인 임계값 | [유사도 히트맵](denoising_similarity/) · [임계값 실험](Threshold_based/) |
| LIBERO 및 RoboCasa24의 클록 고정 지연 | [LIBERO](Thor_archive/snapshot/3floor-thor/runs/thor-libero-fixed-recheck-20261206-205003/) · [RoboCasa24](Thor_archive/snapshot/3floor-thor-robocasa/runs/robocasa-fixed-recheck-20261206-195935/) |
| 초기 GR00T N1.7 이식과 π0.5의 Thor 측정 | [GR00T N1.7](Thor_archive/snapshot/3FLOOR/gr00t-n17-thor-20261205/) · [π0.5](Thor_archive/snapshot/3FLOOR/thor-e2e-20261205/) |
| 모델 내부 지연 분해와 profiler trace | [기본 모델 프로파일링](Thor_archive/provenance/profiling.md) · [프로파일링 결과](Thor_archive/snapshot/deeplearning_cse/final_project/results/) |

## 측정 범위

대표 임계값 비교에서는 LIBERO의 RTX 5090 성공률과 RoboCasa24의 H100 성공률에 Thor 고정 클록 지연을 대응시켰다. Thor가 직접 실행한 에피소드 수와 지연 측정에 쓰인 반복 횟수는 [실험별 기록](Thor_archive/)에 구분해 적었다.

12월 5일 GR00T N1.7 RoboCasa 실험은 BC2 학습 태스크 4개에서 폐루프를 시험했다. 12월 6일 RoboCasa24 임계값별 폐루프 평가는 GR00T N1.6과 Xiaomi-Robotics-1을 사용했다. [GR00T N1.7 파일럿](Thor_archive/snapshot/3FLOOR/gr00t-n17-thor-20261205/plots/success-rate/robocasa-bc2-pilot-task-success-rates.pdf) · [24개 태스크의 Thor 실행 기록](Thor_archive/provenance/robocasa24.md)

[Thor 아카이브](Thor_archive/)에는 실행 코드, 입력 관측, 에피소드 기록, 맵, 프로파일, 그림과 그 생성 과정을 보관했다. [복원 안내](Thor_archive/restore/)에서 외부 모델과 소스 버전, 환경별 설치 기록 및 SHA-256 검증 방법을 확인할 수 있다.
