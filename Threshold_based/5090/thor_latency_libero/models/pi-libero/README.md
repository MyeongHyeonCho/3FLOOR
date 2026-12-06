# Jetson Thor · π0.5 · LIBERO

Dense와 11개 Th 조건에서 태스크 13개를 평가했다. 조건당 시뮬레이션 롤아웃, E2E 재생, Action 재생을 각각 13회 기록했다. 모델의 denoising 스텝은 10회다. 두 지연 패스는 동일한 Dense 관측과 노이즈 시드를 사용했고, 조건당 워밍업 3회는 제외했다.

| 조건 | 성공 | 재사용 셀 | E2E P50 / P90 (ms) | Action P50 / P90 (ms) | Dense 대비 E2E / Action |
|---|---:|---:|---:|---:|---:|
| Dense | 13/13 | 0 | 404.4 / 416.5 | 210.8 / 211.8 | 1.00× / 1.00× |
| Th 0.98 | 13/13 | 157 | 326.5 / 341.5 | 147.2 / 157.1 | 1.24× / 1.43× |
| Th 0.96 | 13/13 | 212 | 307.8 / 313.2 | 124.8 / 125.2 | 1.31× / 1.69× |
| Th 0.94 | 13/13 | 231 | 301.4 / 306.2 | 116.6 / 117.0 | 1.34× / 1.81× |
| Th 0.92 | 12/13 | 247 | 297.0 / 301.2 | 111.2 / 112.0 | 1.36× / 1.90× |
| Th 0.90 | 13/13 | 256 | 289.9 / 295.0 | 106.6 / 107.5 | 1.40× / 1.98× |
| Th 0.88 | 12/13 | 264 | 290.7 / 294.2 | 103.2 / 104.1 | 1.39× / 2.04× |
| Th 0.86 | 13/13 | 265 | 288.2 / 292.6 | 103.8 / 104.6 | 1.40× / 2.03× |
| Th 0.84 | 13/13 | 277 | 278.6 / 288.3 | 98.5 / 99.5 | 1.45× / 2.14× |
| Th 0.82 | 12/13 | 278 | 271.4 / 286.0 | 97.6 / 98.7 | 1.49× / 2.16× |
| Th 0.80 | 13/13 | 283 | 278.5 / 285.2 | 95.9 / 96.9 | 1.45× / 2.20× |
| Th 0.78 | 13/13 | 288 | 281.9 / 289.1 | 94.1 / 95.5 | 1.43× / 2.24× |

## 결과 파일

- [전체 CSV](summary/) · [롤아웃과 타이밍 JSON 아카이브](raw/) · [고정 재사용 맵](maps/)
- [조건별 실행 ID와 맵 SHA-256](provenance/source-runs.csv) · [Dense 관측 해시](provenance/dense-input-sha256.json) · [검증 결과](provenance/verification.json)
- [지연 P50/P90](figures/latency_percentiles.pdf) · [배속과 성공 횟수](figures/speedup_and_success.pdf) · [태스크별 지연 차이](figures/task_paired_latency.pdf) · [스텝별 Action 지연](figures/action_timing_by_step.pdf)
- [스텝·레이어별 맵](figures/reuse_map_grid.pdf) · [Th별 맵 변화](figures/reuse_map_changes.pdf) · [맵 변화 CSV](figures/reuse_map_transitions.csv)

[![E2E와 Action 배속 및 성공 횟수](figures/speedup_and_success.png)](figures/speedup_and_success.pdf)

[![인접 임계값 사이에 새로 재사용하거나 다시 계산하는 셀](figures/reuse_map_changes.png)](figures/reuse_map_changes.pdf)

맵 JSON은 공개 원본 바이트를 보존했다. 측정 JSON의 호스트명과 GPU UUID는 공개용 식별자로 치환했다. Dense 관측 NPZ는 Thor에 보관하며 여기에는 검증 해시를 제공한다.
