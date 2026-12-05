# π0.5 · LIBERO 원본 참조

3FLOOR의 3단계 닫힌 루프 평가 기록을 다시 집계했다. 원본은 `lerobot/pi05_libero_finetuned`를 RTX PRO 5000에서 BF16, eager 모드로 평가했다. 여섯 조건은 동일한 태스크·초기 상태·시드 160개를 공유한다. Spatial은 태스크 0–9마다 초기 상태 10개, LIBERO-10은 태스크 0·8·9마다 초기 상태 20개다. 전체 성공률은 각 에피소드에 동일한 가중치를 준 값이다. [원본 실험 아카이브](../../3FLOOR.tar.gz)

| 조건 | Expert MAC 절감 | Spatial | LIBERO-10 세 태스크 | 전체 |
|---|---:|---:|---:|---:|
| base10 | 0.00% | 97/100 | 50/60 | 147/160 |
| M_40 | 40.05% | 98/100 | 56/60 | 154/160 |
| S6 | 40.00% | 97/100 | 50/60 | 147/160 |
| U_r4 | 39.75% | 99/100 | 52/60 | 151/160 |
| M_60 | 59.62% | 98/100 | 53/60 | 151/160 |
| S4 | 60.00% | 96/100 | 52/60 | 148/160 |

`base10`은 10단계 기준 모델, `S6`·`S4`는 각각 6·4단계 모델이다. `M_40`·`M_60`은 학습된 가중치를 그대로 두고 이전 단계의 attention 또는 MLP 출력을 선택적으로 재사용한다. `U_r4`는 원본의 균일 재사용 대조군이다. MAC 절감률은 각 설정 파일의 `saved_nominal` 값을 사용했다. 분모는 10단계 기준 action expert의 MAC이다. 원본 아카이브에 Jetson Thor 지연시간 실측값이 없어 지연시간 그래프는 제공하지 않는다. 원본 계산식과 측정 절차는 아카이브의 `x2core.py`와 `thor/README.md`에 있다.

- 전체·벤치마크별 성공률. [PNG](success_rates.png) · [PDF](success_rates.pdf)
- Action expert MAC 절감률과 전체 성공률. [PNG](mac_success_tradeoff.png) · [PDF](mac_success_tradeoff.pdf)
- 성공 수, 에피소드 수, 성공률과 MAC 절감률의 원자료. [CSV](stage3_results.csv)
- M_40 재사용 위치. 10단계 × 18개 레이어 × 2개 모듈에서 attention 62칸과 MLP 80칸을 재사용한다. [PNG](reuse_map_M40.png) · [PDF](reuse_map_M40.pdf) · [CSV](reuse_map_M40.csv)
