# Jetson Thor · GR00T N1.6 · RoboCasa24

Dense와 9개 Th 조건에서 태스크 24개를 평가했다. 조건당 시뮬레이션 롤아웃, E2E 재생, Action 재생을 각각 24회 기록했다. 모델의 denoising 스텝은 4회다. 두 지연 패스는 동일한 Dense 관측과 노이즈 시드를 사용했고, 조건당 워밍업 3회는 제외했다.

| 조건 | 성공 | 재사용 셀 | E2E P50 / P90 (ms) | Action P50 / P90 (ms) | Dense 대비 E2E / Action |
|---|---:|---:|---:|---:|---:|
| Dense | 15/24 | 0 | 254.7 / 266.4 | 139.2 / 147.0 | 1.00× / 1.00× |
| Th 0.98 | 16/24 | 38 | 241.2 / 255.2 | 126.0 / 130.4 | 1.06× / 1.10× |
| Th 0.96 | 15/24 | 77 | 224.0 / 240.4 | 113.1 / 117.1 | 1.14× / 1.23× |
| Th 0.94 | 15/24 | 99 | 194.5 / 218.6 | 104.8 / 109.5 | 1.31× / 1.33× |
| Th 0.92 | 16/24 | 111 | 196.2 / 223.9 | 101.6 / 107.6 | 1.30× / 1.37× |
| Th 0.90 | 17/24 | 126 | 161.4 / 179.3 | 88.3 / 93.3 | 1.58× / 1.58× |
| Th 0.88 | 15/24 | 129 | 209.0 / 215.6 | 90.9 / 97.5 | 1.22× / 1.53× |
| Th 0.86 | 17/24 | 137 | 203.2 / 213.7 | 84.1 / 91.0 | 1.25× / 1.66× |
| Th 0.82 | 17/24 | 152 | 198.0 / 210.9 | 72.4 / 82.7 | 1.29× / 1.92× |
| Th 0.78 | 17/24 | 162 | 193.4 / 205.7 | 82.8 / 86.6 | 1.32× / 1.68× |

## 결과 파일

- [전체 CSV](summary/) · [롤아웃과 타이밍 JSON 아카이브](raw/) · [고정 재사용 맵](maps/)
- [조건별 실행 ID와 맵 SHA-256](provenance/source-runs.csv) · [Dense 관측 해시](provenance/dense-input-sha256.json) · [검증 결과](provenance/verification.json)
- [지연 P50/P90](figures/latency_percentiles.pdf) · [배속과 성공 횟수](figures/speedup_and_success.pdf) · [태스크별 지연 차이](figures/task_paired_latency.pdf) · [스텝별 Action 지연](figures/action_timing_by_step.pdf)
- [스텝·레이어별 맵](figures/reuse_map_grid.pdf) · [Th별 맵 변화](figures/reuse_map_changes.pdf) · [맵 변화 CSV](figures/reuse_map_transitions.csv)

[![E2E와 Action 배속 및 성공 횟수](figures/speedup_and_success.png)](figures/speedup_and_success.pdf)

[![인접 임계값 사이에 새로 재사용하거나 다시 계산하는 셀](figures/reuse_map_changes.png)](figures/reuse_map_changes.pdf)

## 실행 이력과 E2E 재측정

기존 실행의 [집계 원본](summary/baseline/)과 두 신규 조건의 [추가 집계](summary/round2_added.csv)를 제공한다. 위 표의 배속은 기존 실행에서 얻은 같은 모델의 Dense P50을 분자로 쓴다. Thor는 120W 동적 클록으로 실행했다.

조건 순서를 교차한 E2E 재측정은 동일한 24개 Dense 관측을 조건당 3번 사용했다. 그래프의 각 방법은 그 방법에서 측정한 Dense P50으로 정규화했다. [재측정 그래프](diagnostics/interleaved-e2e/e2e_comparison.pdf) · [재측정 CSV와 원자료](diagnostics/interleaved-e2e/)

맵 JSON은 공개 원본 바이트를 보존했다. 측정 JSON의 호스트명과 GPU UUID는 공개용 식별자로 치환했다. Dense 관측 NPZ는 Thor에 보관하며 여기에는 검증 해시를 제공한다.
