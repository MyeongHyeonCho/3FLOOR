# CoCo 그림 재현

Python에 Matplotlib와 NumPy를 설치한다. `Threshold_based/summary`에서 아래 명령을 실행한다. CoCo v1.6의 기본 글꼴은 Calibri이며, 설치된 정상·볼드 글꼴에 따라 렌더링이 달라질 수 있다.

```sh
python3 reproduction/plot_latency.py --out .
python3 reproduction/plot_tradeoff.py --out .
python3 reproduction/plot_ditpa_comparison.py
python3 reproduction/plot_threshold_maps.py --from-summary . --out generated_maps
```

지연 그래프는 모델별 `data/latency_*.csv`에서 P50을 읽고, 같은 장비와 패스의 Dense P50으로 배속을 정규화한다. 맵 생성기는 모델별 `maps/`를 읽고 `data/map-index.json`의 SHA-256과 재사용 셀 수를 검증한다.

성공률–지연 trade-off의 세로축은 `data/success_primary.csv`에서 읽는다. LIBERO는 RTX 5090, RoboCasa24는 H100이다. 가로축은 두 벤치마크 모두 `data/latency_thor.csv`의 Jetson Thor 고정 클록 E2E P50이다. 같은 조건끼리 연결한 좌표와 각 표본 수는 `data/success_latency_tradeoff.csv`에 저장한다.

슬라이드용 DiTPA 비교는 네 `success_latency_tradeoff.csv`에서 Dense와 지정된 P50 순위의 Th를 선택하고 해당 맵의 SHA-256을 검증한다. LIBERO DiTPA는 주 조건 성공률 판독표와 연속 스텝 재사용 지연표를 읽는다. RoboCasa24는 사용자 지정 성공률을 적용하고 해당 실험의 지연표를 읽는다. GR00T N1.6은 연속 스텝 재사용 지연과 63.3%를, Xiaomi-Robotics-1은 실제 디노이징 4회 지연과 73.7%를 사용한다. 지연은 같은 모델·벤치마크의 Dense P50을 1로 정규화한다. 조건, 표본 수, 절대 P50과 정규화 값은 `ditpa_comparison/points.csv`에 기록한다. [DiTPA 원자료](../../ditpa_eval/)

성공률은 모델·벤치마크에 맞는 주 평가 이름을 전달해 렌더링한다. 예시는 GR00T N1.6과 RoboCasa24다.

```sh
python3 reproduction/plot_success.py \
  --model 'GR00T N1.6 · RoboCasa24' --primary H100 \
  --data gr00t-robocasa/data --out gr00t-robocasa/figures/success \
  --style reproduction/coco_style.py
```

[지연 CSV 출처](../latency-sources.json) · [CoCo v1.6 원본](https://github.com/MyeongHyeonCho/3FLOOR/blob/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based/5090/additional_th084_th078/reproduction/coco_style.py)
