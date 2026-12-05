| name | family | steps | reused cells | nominal expert FLOPs saved (vs dense 10-step) | source |
|---|---|---|---|---|---|
| P_10 | P | 10 | 36 | 9.9% | `results/ladder/configs_A.json (whole-step reuse, exact enumeration)` |
| P_20 | P | 10 | 72 | 19.9% | `results/ladder/configs_A.json (whole-step reuse, exact enumeration)` |
| P_30 | P | 10 | 108 | 29.8% | `results/ladder/configs_A.json (whole-step reuse, exact enumeration)` |
| P_40 | P | 10 | 144 | 39.7% | `results/ladder/configs_A.json (whole-step reuse, exact enumeration)` |
| P_50 | P | 10 | 180 | 49.7% | `results/ladder/configs_A.json (whole-step reuse, exact enumeration)` |
| M_10 | M | 10 | 31 | 10.0% | `results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)` |
| M_20 | M | 10 | 62 | 20.1% | `results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)` |
| M_30 | M | 10 | 101 | 30.0% | `results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)` |
| M_40 | M | 10 | 142 | 40.1% | `results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)` |
| M_50 | M | 10 | 181 | 50.2% | `results/q4_configs.json (cell map, Q3 train-20 mean sensitivity / MAC, DP)` |
| N7_s600 | DSE | 7 | 108 | 60.2% | `configs_dse_sr/N7_s600.json (7-step schedule + reuse map, stage-6 DSE)` |
| N7_s700 | DSE | 7 | 146 | 70.3% | `configs_dse_sr/N7_s700.json (7-step schedule + reuse map, stage-6 DSE)` |
| MD_10 | MD | 10 | 31 | 10.0% | `results/stage9/configs_md.json (cell map, median objective over 140 pool calls)` |
| MD_20 | MD | 10 | 62 | 20.1% | `results/stage9/configs_md.json (cell map, median objective over 140 pool calls)` |
| MD_30 | MD | 10 | 100 | 30.1% | `results/stage9/configs_md.json (cell map, median objective over 140 pool calls)` |
| MD_40 | MD | 10 | 142 | 40.1% | `results/stage9/configs_md.json (cell map, median objective over 140 pool calls)` |
| MD_50 | MD | 10 | 181 | 50.0% | `results/stage9/configs_md.json (cell map, median objective over 140 pool calls)` |
| G_10 | G | 10 | 35 | 10.2% | `results/stage9/greedy_state.json (exact greedy on 40 pool calls)` |
| G_20 | G | 10 | 73 | 20.0% | `results/stage9/greedy_state.json (exact greedy on 40 pool calls)` |
| G_30 | G | 10 | 109 | 30.0% | `results/stage9/greedy_state.json (exact greedy on 40 pool calls)` |
| G_40 | G | 10 | 146 | 40.2% | `results/stage9/greedy_state.json (exact greedy on 40 pool calls)` |
| G_50 | G | 10 | 181 | 50.1% | `results/stage9/greedy_state.json (exact greedy on 40 pool calls)` |
| MBU_10 | MBU | 10 | 31 | 10.0% | `results/stage9/configs_bu.json (M with Bubbling-Union constraint)` |
| MBU_20 | MBU | 10 | 62 | 20.1% | `results/stage9/configs_bu.json (M with Bubbling-Union constraint)` |
| MBU_30 | MBU | 10 | 102 | 30.2% | `results/stage9/configs_bu.json (M with Bubbling-Union constraint)` |
| MBU_40 | MBU | 10 | 143 | 40.3% | `results/stage9/configs_bu.json (M with Bubbling-Union constraint)` |
| MBU_50 | MBU | 10 | 181 | 50.2% | `results/stage9/configs_bu.json (M with Bubbling-Union constraint)` |
| L_10 | L | 10 | 38 | 10.5% | `results/ladder/configs_A.json ((step, layer) unit)` |
| L_20 | L | 10 | 74 | 20.4% | `results/ladder/configs_A.json ((step, layer) unit)` |
| L_30 | L | 10 | 110 | 30.4% | `results/ladder/configs_A.json ((step, layer) unit)` |
| L_40 | L | 10 | 146 | 40.3% | `results/ladder/configs_A.json ((step, layer) unit)` |
| L_50 | L | 10 | 182 | 50.2% | `results/ladder/configs_A.json ((step, layer) unit)` |
