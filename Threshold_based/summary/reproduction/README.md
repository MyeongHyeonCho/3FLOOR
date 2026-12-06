# CoCo 그림 재현

Python에 Matplotlib와 NumPy를 설치한다. `Threshold_based/summary`에서 아래 명령을 실행한다. CoCo v1.6의 기본 글꼴은 Calibri이며, 설치된 정상·볼드 글꼴에 따라 렌더링이 달라질 수 있다.

```sh
python3 reproduction/plot_latency.py --out .
python3 reproduction/plot_tradeoff.py --out .
python3 reproduction/plot_threshold_maps.py --from-summary . --out generated_maps
```

지연 그래프는 모델별 `data/latency_*.csv`에서 P50을 읽고, 같은 장비와 패스의 Dense P50으로 배속을 정규화한다. 맵 생성기는 모델별 `maps/`를 읽고 `data/map-index.json`의 SHA-256과 재사용 셀 수를 검증한다.

성공률은 모델·벤치마크에 맞는 주 평가 이름을 전달해 렌더링한다. 예시는 GR00T N1.6과 RoboCasa24다.

```sh
python3 reproduction/plot_success.py \
  --model 'GR00T N1.6 · RoboCasa24' --primary H100 \
  --data gr00t-robocasa/data --out gr00t-robocasa/figures/success \
  --style reproduction/coco_style.py
```

[지연 CSV 출처](../latency-sources.json) · [CoCo v1.6 원본](https://github.com/MyeongHyeonCho/3FLOOR/blob/5856edde89032a9edafedc272d8c5619074f6775/Threshold_based/5090/additional_th084_th078/reproduction/coco_style.py)
