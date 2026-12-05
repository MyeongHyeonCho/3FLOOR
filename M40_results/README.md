# M40 재사용 맵 실험 결과

[세 조합 한눈에 보기](comparison_overview.pdf) · [요약 PNG](comparison_overview.png) · [짝지은 에피소드 비교 CSV](paired_results.csv)

| 모델 · 벤치마크 | 플롯 모음 | 조건별 데이터 | 태스크별 데이터 |
| --- | --- | --- | --- |
| GR00T N1.6 · LIBERO | [PDF 9쪽](groot-n1.6-libero/plots.pdf) · [개별 그림](groot-n1.6-libero/README.md) | [CSV](groot-n1.6-libero/metrics.csv) | [CSV](groot-n1.6-libero/task_metrics.csv) |
| GR00T N1.6 · RoboCasa Kitchen 24 | [PDF 9쪽](groot-n1.6-robocasa24/plots.pdf) · [개별 그림](groot-n1.6-robocasa24/README.md) | [CSV](groot-n1.6-robocasa24/metrics.csv) | [CSV](groot-n1.6-robocasa24/task_metrics.csv) |
| Xiaomi-Robotics-1 · RoboCasa Kitchen 24 | [PDF 9쪽](xiaomi-robotics-1-robocasa24/plots.pdf) · [개별 그림](xiaomi-robotics-1-robocasa24/README.md) | [CSV](xiaomi-robotics-1-robocasa24/metrics.csv) | [CSV](xiaomi-robotics-1-robocasa24/task_metrics.csv) |
| π0.5 · LIBERO 원본 | [원본 아카이브 기반 그림](pi05-libero-reference/README.md) | [CSV](pi05-libero-reference/stage3_results.csv) | — |

새 실험의 각 모음에는 E2E 지연시간(중앙값·p90), 10-step 대비 배속, 성공률과 짝지은 성공·실패 전환, 지연시간–성공률 산점도, 태스크별 지표, expert MAC과 실측 지연시간 절감률, 검증 관측의 액션 오차, 10-step 및 기본 스텝 M40 맵이 들어 있다. LIBERO는 Spatial과 LIBERO-10 성공률을 각각 제공한다. 두 RoboCasa 조합은 모델 기본 스텝을 기준으로 한 지연시간과 성공률을 추가로 제공한다.

지연시간은 RTX 5090 배치 1에서 저장된 관측으로 태스크·조건당 2회 측정했다. 폐루프 성공률은 조건당 LIBERO 160개, RoboCasa 24개 에피소드로 계산했다. π0.5 원본은 성공률과 MAC 기록을 제공하며 Thor E2E 시간 실측 기록은 없다.

[네 모델·벤치마크 조합의 10-step M40 맵 모음 PDF, 4쪽](M40_maps.pdf)

## CoCo Style Figure v1.6

모든 PNG와 PDF를 고정 원본 캔버스로 다시 생성했다. 한 패널은 37.41 × 12.42 cm, 여러 패널과 재사용 맵은 74.83 × 13.13 cm를 사용했다. 범례와 플롯 테두리는 1.20 pt다. 범례 좌우가 플롯에 맞는지, 렌더링된 항목 사이 실제 빈 공간이 같은지, 선형 수치 Y축의 끝이 최외곽 눈금에 맞는지 확인했다. 24 pt 눈금과 범례 상자가 겹치지 않도록 범례와 플롯 사이 간격(LYT-02)을 0.10 in에서 0.18 in로 조정했다.

Calibri가 설치되어 있지 않아 규격에서 허용한 Carlito를 24 pt로 사용했다. PNG는 300 DPI이며 PDF에는 글꼴과 벡터 도형을 포함했다. 기존 검증 액션 오차의 로그 축을 유지했다. 기본 스텝 M40은 좁은 태스크별 그림에서 아래첨자 4 또는 5로 표시했다. 방향 화살표가 있는 Kitchen 태스크는 pick-and-place를 뜻한다.

[렌더링 검증 기록](coco_style_validation.json)

## 맵의 계산·재사용 셀

맵의 가로축은 0부터 시작하는 denoising step이고 세로축은 action expert의 레이어다. 각 셀의 위쪽 띠는 attention, 아래쪽 띠는 MLP다. 파란색은 같은 레이어·분기의 직전 계산 출력을 재사용하는 위치다. CSV의 `reused` 값은 재사용이면 1, 새 계산이면 0이다.

| 모델 · 벤치마크 | 10-step 맵 | 기본 스케줄 맵 |
| --- | --- | --- |
| π0.5 · LIBERO | [PDF](pi05_reference_M40.pdf) · [셀 CSV](pi05_reference_M40.csv) | 기본 10스텝과 동일 |
| GR00T N1.6 · LIBERO | [PDF](groot16_libero_M40.pdf) · [셀 CSV](groot16_libero_M40.csv) | 4스텝 [PDF](groot16_libero_native_M40.pdf) · [셀 CSV](groot16_libero_native_M40.csv) |
| GR00T N1.6 · RoboCasa Kitchen 24 | [PDF](groot16_robocasa_M40.pdf) · [셀 CSV](groot16_robocasa_M40.csv) | 4스텝 [PDF](groot16_robocasa_native_M40.pdf) · [셀 CSV](groot16_robocasa_native_M40.csv) |
| Xiaomi-Robotics-1 · RoboCasa Kitchen 24 | [PDF](xiaomi_robocasa_M40.pdf) · [셀 CSV](xiaomi_robocasa_M40.csv) | 5스텝 [PDF](xiaomi_robocasa_native_M40.pdf) · [셀 CSV](xiaomi_robocasa_native_M40.csv) |
