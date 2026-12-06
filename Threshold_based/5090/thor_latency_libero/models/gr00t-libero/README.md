# Jetson Thor · GR00T N1.6 · LIBERO

Dense와 11개 Th 조건에서 태스크 13개를 평가했다. 조건당 시뮬레이션 롤아웃, E2E 재생, Action 재생을 각각 13회 기록했다. 모델의 denoising 스텝은 4회다. 두 지연 패스는 동일한 Dense 관측과 노이즈 시드를 사용했고, 조건당 워밍업 3회는 제외했다.

| 조건 | 성공 | 재사용 셀 | E2E P50 / P90 (ms) | Action P50 / P90 (ms) | Dense 대비 E2E / Action |
|---|---:|---:|---:|---:|---:|
| Dense | 13/13 | 0 | 248.0 / 257.8 | 139.7 / 144.5 | 1.00× / 1.00× |
| Th 0.98 | 13/13 | 47 | 230.1 / 243.5 | 119.9 / 122.6 | 1.08× / 1.17× |
| Th 0.96 | 13/13 | 81 | 183.5 / 236.3 | 113.3 / 116.2 | 1.35× / 1.23× |
| Th 0.94 | 13/13 | 105 | 180.3 / 222.4 | 111.8 / 114.2 | 1.38× / 1.25× |
| Th 0.92 | 13/13 | 119 | 223.5 / 232.1 | 103.5 / 108.5 | 1.11× / 1.35× |
| Th 0.90 | 13/13 | 130 | 194.5 / 206.3 | 93.8 / 97.3 | 1.27× / 1.49× |
| Th 0.88 | 13/13 | 138 | 188.6 / 193.9 | 93.1 / 93.6 | 1.31× / 1.50× |
| Th 0.86 | 13/13 | 145 | 185.1 / 194.4 | 93.1 / 98.5 | 1.34× / 1.50× |
| Th 0.84 | 13/13 | 147 | 194.2 / 200.6 | 80.9 / 83.5 | 1.28× / 1.73× |
| Th 0.82 | 13/13 | 158 | 194.1 / 201.1 | 83.3 / 85.8 | 1.28× / 1.68× |
| Th 0.80 | 12/13 | 164 | 188.9 / 194.0 | 82.3 / 87.2 | 1.31× / 1.70× |
| Th 0.78 | 13/13 | 169 | 183.4 / 193.6 | 84.8 / 88.1 | 1.35× / 1.65× |

## 결과 파일

- [전체 CSV](summary/) · [롤아웃과 타이밍 JSON 아카이브](raw/) · [고정 재사용 맵](maps/)
- [조건별 실행 ID와 맵 SHA-256](provenance/source-runs.csv) · [Dense 관측 해시](provenance/dense-input-sha256.json) · [검증 결과](provenance/verification.json)
- [지연 P50/P90](figures/latency_percentiles.pdf) · [배속과 성공 횟수](figures/speedup_and_success.pdf) · [태스크별 지연 차이](figures/task_paired_latency.pdf) · [스텝별 Action 지연](figures/action_timing_by_step.pdf)
- [스텝·레이어별 맵](figures/reuse_map_grid.pdf) · [Th별 맵 변화](figures/reuse_map_changes.pdf) · [맵 변화 CSV](figures/reuse_map_transitions.csv)

[![E2E와 Action 배속 및 성공 횟수](figures/speedup_and_success.png)](figures/speedup_and_success.pdf)

[![인접 임계값 사이에 새로 재사용하거나 다시 계산하는 셀](figures/reuse_map_changes.png)](figures/reuse_map_changes.pdf)

맵 JSON은 공개 원본 바이트를 보존했다. 측정 JSON의 호스트명과 GPU UUID는 공개용 식별자로 치환했다. Dense 관측 NPZ는 Thor에 보관하며 여기에는 검증 해시를 제공한다.
