# RTX 5090 · LIBERO 추가 임계값 0.88과 0.86

π0.5와 GR00T N1.6에서 임계값 0.88과 0.86을 추가해 각각 130개의 동일한 초기 상태로 평가했다. 이번에 추가한 폐루프 에피소드는 520개, 단독 GPU에서 측정한 정책 호출은 520개다. 전체 여덟 조건의 비교에는 [기존 dense·0.98·0.96·0.94 실측](https://github.com/MyeongHyeonCho/3FLOOR/tree/5eb13dad6c19b63e73af6c2dba1021650c26681d/Threshold_based/5090)과 [0.92·0.90 실측](https://github.com/MyeongHyeonCho/3FLOOR/tree/a917b89324fc3782077d7d9eda94716b811c4bf9/Threshold_based/5090/additional_th092_th090)을 포함했다. 각 모델의 프로파일링 26회와 기존 여섯 조건의 수치를 재사용했다.

[모든 그림](figures/README.md) · [조건별 비교](summary.csv) · [태스크별 비교](by_task.csv) · [짝지은 성공 전환](paired_success.csv) · [짝지은 지연시간](paired_latency.csv)

| 모델 | 조건 | 성공 | 성공률 | 재사용 칸 | E2E P50 | E2E P90 | dense 대비 속도 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| π0.5 | dense | 125/130 | 96.15% | 0/360 | 158.52 ms | 160.57 ms | 1.000× |
| π0.5 | th0.98 | 126/130 | 96.92% | 157/360 | 133.20 ms | 135.94 ms | 1.190× |
| π0.5 | th0.96 | 129/130 | 99.23% | 212/360 | 125.14 ms | 127.23 ms | 1.267× |
| π0.5 | th0.94 | 123/130 | 94.62% | 231/360 | 121.89 ms | 124.09 ms | 1.301× |
| π0.5 | th0.92 | 126/130 | 96.92% | 247/360 | 119.89 ms | 122.09 ms | 1.322× |
| π0.5 | th0.90 | 126/130 | 96.92% | 256/360 | 118.15 ms | 120.76 ms | 1.342× |
| π0.5 | th0.88 | 125/130 | 96.15% | 264/360 | 116.97 ms | 118.78 ms | 1.355× |
| π0.5 | th0.86 | 124/130 | 95.38% | 265/360 | 116.51 ms | 119.21 ms | 1.361× |
| GR00T N1.6 | dense | 125/130 | 96.15% | 0/256 | 83.88 ms | 85.73 ms | 1.000× |
| GR00T N1.6 | th0.98 | 129/130 | 99.23% | 47/256 | 78.38 ms | 80.07 ms | 1.070× |
| GR00T N1.6 | th0.96 | 126/130 | 96.92% | 81/256 | 74.04 ms | 75.87 ms | 1.133× |
| GR00T N1.6 | th0.94 | 127/130 | 97.69% | 105/256 | 70.28 ms | 72.12 ms | 1.193× |
| GR00T N1.6 | th0.92 | 127/130 | 97.69% | 119/256 | 67.27 ms | 69.04 ms | 1.247× |
| GR00T N1.6 | th0.90 | 130/130 | 100.00% | 130/256 | 65.52 ms | 67.58 ms | 1.280× |
| GR00T N1.6 | th0.88 | 128/130 | 98.46% | 138/256 | 64.32 ms | 66.21 ms | 1.304× |
| GR00T N1.6 | th0.86 | 126/130 | 96.92% | 145/256 | 62.81 ms | 64.60 ms | 1.336× |

## 실험 조건

- LIBERO-Spatial 태스크 0–9는 최대 280 환경 스텝, LIBERO-10 태스크 0·8·9는 최대 520 스텝이다. 프로파일링은 태스크당 init 20·21, 평가는 init 0–9이다. 각 조건의 성공률 분모는 Spatial 100회와 LIBERO-10 30회다.
- π0.5는 네이티브 10스텝 × 18층, GR00T N1.6은 4스텝 × 32층이다. 각 층의 attention/MLP를 독립적으로 처리한다. 두 정책 모두 호출당 최대 10개 액션을 실행한다. 첫 denoising 스텝은 항상 계산한다. 에피소드마다 같은 총 가중치를 준 경험적 코사인 P10이 임계값 이상이면 마지막 실제 계산 출력을 재사용한다.
- 직렬·병렬 비교 18건 중 18건에서 비교 필드가 모두 일치했다. 공식 롤아웃의 동시 워커 한도는 3개였다. 검증용 실행은 성공률 분모에서 제외했다. [병렬 동등성 기록](provenance/parallel_conformance.json) · [스케줄](provenance/rollout_schedule.json)
- 공식 지연시간은 130개 held-out 에피소드의 첫 dense 관측과 CPU 노이즈 시드를 고정해 각 조건에서 한 번씩 측정했다. GPU 단독, 배치 1, 제외한 워밍업 3회 후 측정했다. 입력 전처리부터 CPU 액션 배열 반환까지 GPU 동기화를 포함한다. 시뮬레이터와 리셋은 측정 밖에 있다. 병렬 폐루프 에피소드 JSON의 호출별 지연시간은 진단용이다. 추가 조건은 후속 세션에서 측정했으므로 과거 조건과의 지연시간 차이에는 세션 간 변동이 포함될 수 있다.
- 폐루프 초기 상태와 지시문은 동일하다. 같은 초기 상태에서 첫 관측 해시가 dense와 다른 에피소드 수는 추가 520회 중 0개였다. 첫 관측 해시가 같으면 동일 조건에서 최초 액션까지 비트 단위로 대조했다.
- 속도비는 기준 P50과 비교 대상 P50의 비율이다. paired_latency.csv의 paired saving은 같은 입력에서 기준 지연시간에서 대상 지연시간을 뺀 값이다. paired_success.csv의 McNemar p는 양측 정확검정의 다중비교 보정 전 값이다.

## 원자료와 재현

- [π0.5 에피소드 260개](pi-libero/eval-additional.tar.gz) · [GR00T 에피소드 260개](gr00t-libero/eval-additional.tar.gz) · [두 모델 평가 계획](plan.json) · [원자료별 SHA-256과 크기](artifact_manifest.json)
- [π0.5의 맵](pi-libero/maps/) · [GR00T의 맵](gr00t-libero/maps/) · [π0.5 독립 지연시간](pi-libero/latency/) · [GR00T 독립 지연시간](gr00t-libero/latency/) · [맵 검증](provenance/audit-extension-maps.json) · [최종 검증](provenance/audit-extension-final.json)
- [추가 조건용 실행 코드](reproduction/th-cosine-5090-088-086/)와 [기존 어댑터·실행 환경·코드](https://github.com/MyeongHyeonCho/3FLOOR/tree/5eb13dad6c19b63e73af6c2dba1021650c26681d/Threshold_based/5090/reproduction)를 같은 프로젝트 루트에 복원한다. 기존 원자료의 프로파일을 압축 해제한 뒤 추가 실행 작업 디렉터리에 모델별 profile을 연결한다. 측정 입력 배열은 공개 산출물에서 제외했다. 원본 dense 평가를 다시 실행하면 첫 관측 캐시를 복원할 수 있다. 저장된 관측·액션 SHA-256으로 복원 결과를 대조한다. 배포된 셸 래퍼의 TH_PROJECT는 원래 프로젝트 절대 경로다.

이 디렉터리에서 결과 파일을 검사하고 추가 에피소드를 풀 수 있다.

```bash
sha256sum -c artifact_checksums.sha256
tar -xzf pi-libero/eval-additional.tar.gz
tar -xzf gr00t-libero/eval-additional.tar.gz
```
