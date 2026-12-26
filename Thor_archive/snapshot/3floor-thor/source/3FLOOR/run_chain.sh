#!/bin/bash
# exp2 chain: stage 1 (collect, resumable) -> stage 2 (split, Q2/Q3, Q4, report) -> stage 3 (select, compile check, Q1, SR).
# Each stage script gates every work unit on an idle GPU1 (gpu_gate). Do not edit while running.
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
cd $D
echo "[$(date '+%m-%d %H:%M:%S')] run_chain.sh: restarted chain (gate now excludes own GPU util; stage-1 resumes from saved episodes)" >> STATUS
bash run_stage1.sh
bash run_stage2.sh && bash run_stage3.sh
