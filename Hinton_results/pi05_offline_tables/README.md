# π0.5 offline 결과 원자료 (CSV)

논문 그림에 바로 쓸 수 있도록 Hinton의 π0.5 offline 결과 파일을 CSV로 옮겼다. 새로 실행하지 않고 기존 결과에서 값을 뽑기만 했다(`export_tables.py`, CPU). 모든 값은 action MSE다. 호출마다 action 50 × 7(정규화)을 비교하며, 기준은 같은 noise로 돌린 10-step 출력이다. 절감은 action expert 연산(MAC) 기준이고, 호출 전체 기준으로는 약 0.077배다.

| 파일 | 내용 | 원본 (실험 디렉터리 `exp2_module_reuse/`) |
| --- | --- | --- |
| `dse_median_10_90.csv` | 절감 10–90%에서 step만(S) · 재사용만(N = 10) · 혼합(DSE 최선)의 test 중앙값과 p90 | `results/dse/report.json` |
| `dse_long.csv` | 위 세 방법의 전체 점: step만 9개, 재사용만 31개, 혼합 32개(목표 2.5% 간격) | `results/dse/report.json` |
| `sweep_offline.csv` | 5단계 threshold sweep: S9–S1과 재사용 family M, Mg, Mx, U | `results/sweep/offline_report.json` |
| `stage9_test.csv` | 9단계(최종) 비교: 절감 10–50%에서 P, M, MD, MD40, G, L, S, MBU의 test 중앙값, 평균, p90 | `results/stage9/report.json` |
| `maps_summary.csv` | Thor 맵 32개 요약: 절감, 재사용 칸 수, 재사용이 있는 step, 통째로 재사용하는 step | `thor_release/maps/*.json` |
| `maps_cells.csv` | 같은 32개 맵의 재사용 칸 전체: 한 행이 (config, step, layer, module) 하나 | `thor_release/maps/*.json` |

## 측정 조건

- **공통**: test 140 call(Spatial 70 + LIBERO-10 70), eager, bf16. 학습은 하지 않았다.
- **DSE (`dse_*`)**: config 선택은 train 140 call의 중앙값으로 하고, 값은 test 140 call에서 쟀다. 혼합은 목표 절감 구간 [t, t + 2.5%)에서 train 중앙값이 가장 낮은 config다. 평가는 GPU1 RTX PRO 5000 17 unit과 GPU0 RTX PRO 6000 Max-Q 11 unit에 나눠 돌렸고, GPU0은 다른 사용자 작업과 공유했으며 메모리 상한은 10 GiB였다. 비교는 같은 unit(같은 GPU) 안에서만 했다. 절감 10–30%에서는 혼합 최선이 재사용만과 같은 config다. 90%에서는 재사용만으로 갈 수 있는 상한이 89.4%라서 값이 없다.
- **sweep (`sweep_offline.csv`)**: GPU1에서 한 번 평가했다(batch 10). `matched_S`는 같은 절감의 step 축소이고, `win_frac_vs_S`는 그 S보다 오차가 작은 call의 비율이다.
- **9단계 (`stage9_test.csv`)**: MBU만 GPU0(`gpu` = 0)이고 나머지는 모두 GPU1이다. `win_vs_P`는 P보다 오차가 작은 call의 비율이고, P 행에서는 비어 있다. `tail_flag`가 True이면 평균이나 p90이 같은 평가의 M보다 2배 넘게 나쁘다는 뜻이다.
- **step만 값의 차이**: 같은 step 수라도 표마다 값이 조금 다르다. 예를 들어 9-step은 DSE에서 1.83e-5, sweep·9단계에서 1.84e-5다. 평가 unit(GPU, batch 묶음)이 달라서 생기는 차이다. 그림 하나 안에서는 같은 파일의 값만 쓰는 것이 맞다.

## 자주 찾는 값

- **P_40 맵**: step 1, 2, 4, 5를 통째로 재사용한다(18층 × attn·mlp = step당 36칸, 합계 144칸, expert 절감 39.7%). step 0과 9는 항상 계산하고, 연속 재사용은 2회까지다. P_50은 여기에 step 7이 더해진다.
- **P의 test p90 (9단계)**: 40%는 4.07e-4, 50%는 5.05e-4다(GPU1).
- **호출 1회 연산 (batch 1, 계산값)**: VLM 1987 + SigLIP 330 + expert 194 = 2512 GMAC이고, 비율로는 79% · 13% · 7.7%다.

재현하려면 `exp2_module_reuse/` 안에서 `python3 export_tables.py <출력 폴더>`를 실행한다.
