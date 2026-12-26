# Jetson Thor · LIBERO threshold-based latency

Jetson Thor에서 실행한 `thor-libero-init0-20261206-121913`의 결과다. 정식 실험은 2026-12-06 12:30:33–13:38:32 KST에 실행했다. π0.5는 기본 10-step, GR00T N1.6은 기본 4-step을 사용했다. [고정 실행 계획서](https://github.com/MyeongHyeonCho/3FLOOR/blob/1ac7f60c08c084202ed94debe6e1e63ace108266/Threshold_based/Thor_latency/README.md)

LIBERO-Spatial 0–9와 LIBERO-10 0·8·9를 모두 `init=0`으로 실행했다. 모델마다 Dense와 Th 0.98–0.78의 12조건에서 태스크당 한 번씩 실행해 **롤아웃 312개 키**를 검증했다. 각 모델의 Dense 첫 관측 13개를 재사용해 **E2E 312호출**과 **action 312호출**을 별도 측정했다. 두 패스에서 관측, 노이즈 시드, 액션 해시가 312쌍 모두 일치했다. 재생의 추가 롤아웃은 0회이고 각 패스의 제외 워밍업은 72호출이다. [검증 결과](provenance/verification.json)

## 결과

| 모델 | 조건 | 성공 | E2E P50 / P90 | Action P50 / P90 | Dense 대비 E2E / action |
|---|---|---:|---:|---:|---:|
| π0.5 | Dense | 13/13 | 404.4 / 416.5 ms | 210.8 / 211.8 ms | 1.00× / 1.00× |
| π0.5 | Th 0.80 | 13/13 | 278.5 / 285.2 ms | 95.9 / 96.9 ms | 1.45× / 2.20× |
| GR00T N1.6 | Dense | 13/13 | 248.0 / 257.8 ms | 139.7 / 144.5 ms | 1.00× / 1.00× |
| GR00T N1.6 | Th 0.94 | 13/13 | 180.3 / 222.4 ms | 111.8 / 114.2 ms | 1.38× / 1.25× |

표에는 Dense와 13/13을 달성한 조건 중 E2E P50 최저값을 담았다. 배속은 같은 모델의 Dense P50을 해당 조건의 P50으로 나눈 값이다. 최저 action P50은 π0.5에서 Th 0.78의 94.1 ms (2.24×), GR00T에서 Th 0.84의 80.9 ms (1.73×)였다. [전체 24조건 집계](summary/summary.csv) · [태스크별 비교](summary/paired_task_latency.csv) · [step별 action 지연](summary/component_by_step.csv)

[![Jetson Thor Dense 대비 E2E 및 action P50 배속](figures/speedup_vs_dense.png)](figures/speedup_vs_dense.pdf)

## 파일

| 폴더 | 내용 |
|---|---|
| [`summary/`](summary/) | 모델·조건별 성공, P50·P90, Dense 대비 배속, 태스크별 차이, action step별 지연 |
| [`figures/`](figures/) | E2E, action, Dense 대비 배속, 성공 횟수, 대응 태스크 지연 차이. 6종을 PNG와 PDF로 제공 |
| [`raw/pi-libero/`](raw/pi-libero/) · [`raw/gr00t-libero/`](raw/gr00t-libero/) | 모델당 롤아웃 JSON 156개, E2E·action 조건 JSON 각 12개, 고정 맵 JSON 11개 |
| [`environment/`](environment/) | Thor 플랫폼, 전력·클록·온도, 소프트웨어 버전, CUDA·BF16·EGL·모델 스모크 |
| [`provenance/`](provenance/) | 실행 행렬, 체크포인트 리비전과 SHA-256, 맵 인덱스, Dense 관측 해시, 소스 리비전과 패치, 최종 검증 |

모델별 압축 파일은 각각 `eval/`, `latency/`, `component/`, `maps/`부터 풀린다. 첫 관측 NPZ 26개는 Thor 내부 NVMe에 보관하며, 공개 패키지에는 파일 SHA-256, 초기 관측 SHA-256, 노이즈 시드를 담았다. 공개 원자료의 호스트와 GPU 식별자는 각각 `thor-run-host`, `thor-run-gpu`로 기록했다. [Dense 관측 해시](provenance/dense-input-sha256.json) · [공개 파일 SHA-256](artifact_checksums.sha256)
