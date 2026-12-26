#!/bin/bash
# Stage 2 chain: waits for the stage-1 process (PID given as $1) to exit, then split -> Q2/Q3 -> Q4 -> report.
# Every python step gates each work unit on an idle GPU1 (gpu_gate). Do not edit while running.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "run_stage2.sh: waiting for stage-1 pid $W"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
n=$(ls obs/*.pt 2>/dev/null | wc -l); if [ "$n" -lt 35 ]; then S "run_stage2.sh: only $n/35 episodes in obs/ -> stop"; exit 1; fi
python -u analyze.py split > logs/stage2_split.log 2>&1 || { S "split FAILED"; exit 1; }
python -u analyze.py q2q3 --q3-n 20 > logs/stage2_q2q3.log 2>&1 || { S "q2q3 FAILED (see logs/stage2_q2q3.log)"; exit 1; }
CUDA_VISIBLE_DEVICES="" python -u report.py > logs/report_q2q3.log 2>&1 || S "report after q2q3 FAILED"
python -u analyze.py q4 > logs/stage2_q4.log 2>&1 || { S "q4 FAILED (see logs/stage2_q4.log)"; exit 1; }
CUDA_VISIBLE_DEVICES="" python -u report.py > logs/report_q4.log 2>&1 || S "report after q4 FAILED"
S "run_stage2.sh: STAGE2 DONE"
