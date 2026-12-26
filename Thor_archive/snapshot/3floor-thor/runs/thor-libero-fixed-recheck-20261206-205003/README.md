# Jetson Thor · LIBERO 고정 클록 재측정

두 모델 모두 Dense부터 Th 0.78까지 E2E P50과 Action P50이 매 조건에서 감소했다.

| 모델 | E2E P50 Dense → Th 0.78 | E2E 배속 | Action P50 Dense → Th 0.78 | Action 배속 |
|---|---:|---:|---:|---:|
| π0.5 | 364.62 → 246.48 ms | 1.48× | 209.37 → 93.61 ms | 2.24× |
| GR00T N1.6 | 191.84 → 130.02 ms | 1.48× | 130.51 → 67.72 ms | 1.93× |

같은 호출에서 잰 VLM P50은 π0.5의 PaliGemma prefix가 136.27–136.60 ms, GR00T의 backbone이 48.49–48.66 ms였다. 기존 동적 클록에서 180.28 → 223.52 ms로 증가했던 GR00T Th 0.94→0.92의 E2E P50은 이번에 159.29 → 152.17 ms로 감소했다. 기존과 현재는 클록 정책과 실행 순서가 함께 다르다.

## 측정 방법

원 실행에서 검증한 LIBERO-Spatial 0–9와 LIBERO-10 0·8·9의 init 0 Dense 첫 관측 13개와 고정 맵 22개를 재사용했다. 모델을 메모리에 둔 채 조건 순서를 균형 있게 교차했고, 워밍업 3회 이후 같은 관측을 조건별로 3번 재생했다. 조건당 39회로 두 모델의 E2E 패스 936호출과 같은 호출 VLM·Action 계측 패스 936호출을 검증했다. Action은 π0.5 Gemma expert 10회와 GR00T action DiT 4회의 CUDA 이벤트 시간을 각각 합산했다. 관측·노이즈 시드·액션 해시는 원본과 같았고 추가 롤아웃은 0회다.

Thor 120W 모드에서 GPU 1,386 MHz, EMC 4,266 MHz, CPU 2,601 MHz로 측정했다. 시작·종료 클록 상·하한과 클록 표본 3,151개가 설정과 일치했다. 주기 표본이 측정 구간에 겹친 호출은 1,814/1,872회였다.

## 파일

- π0.5 · [E2E 그래프](figures/pi-libero/03_policy_latency.pdf) · [Action 그래프](figures/pi-libero/action_latency.pdf)
- GR00T N1.6 · [E2E 그래프](figures/gr00t-libero/03_policy_latency.pdf) · [Action 그래프](figures/gr00t-libero/action_latency.pdf)
- [전체 조건 CSV](summary.csv) · [스텝별 Action CSV](component_by_step.csv) · [인접 Th 대응 비교](paired_adjacent_thresholds.csv)
- [π0.5 원자료](pi-libero/) · [GR00T 원자료](gr00t-libero/) · [호출·해시 검증](verification-latency.json) · [클록 검증](clock-verification.json)
