# Jetson Thor 그림 재현

Python 3에 NumPy와 Matplotlib를 설치한다. 아래 명령은 `Threshold_based/Thor_latency/results/reproduction`에서 실행하며 π0.5 · LIBERO 결과를 예로 든다. 다른 모델은 같은 결과 인덱스에서 모형 이름과 디렉터리를 바꾸면 된다.

```bash
model=../../../5090/thor_latency_libero/models/pi-libero
python3 plot_latency.py --pair pi-libero --tables "$model/summary" --out generated/pi-libero
python3 plot_reuse_maps.py --maps pi-libero "$model/maps" --out generated/maps
```

지연 그림은 공개 CSV의 실측값과 임계값 순서를 사용한다. 대응 태스크 그림에서 양수는 Dense 대비 지연 감소를 뜻한다. 맵 그림은 JSON의 스텝·레이어·분기 키를 읽으며, 그림에 사용하는 맵의 SHA-256을 각 모델의 인덱스와 확인한다. 인접 임계값 사이의 변화는 셀 집합의 차이로 산출한다.

RoboCasa24의 교차 순서 재측정은 모델별 진단 CSV로 재현할 수 있다. 명령은 같은 디렉터리에 PNG와 PDF를 다시 생성한다.

```bash
diagnostic=../../../5090/thor_latency_robocasa24/models/xiaomi-robocasa/diagnostics/interleaved-e2e
python3 plot_interleaved.py --diagnostic "$diagnostic"
```

[전체 결과 인덱스](../)
