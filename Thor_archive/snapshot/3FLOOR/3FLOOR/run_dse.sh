#!/bin/bash
# Stage 6 two-knob DSE (steps N x module reuse), offline only. Starts after the stage-5 sweep (PID $1) ends.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "stage6 DSE: queued after stage-5 sweep (PID $W)"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
python -u dse.py q3 > logs/dse_q3.log 2>&1 || { S "stage6 DSE q3 FAILED (logs/dse_q3.log)"; exit 1; }
python -u dse.py eval > logs/dse_eval.log 2>&1 || { S "stage6 DSE eval FAILED (logs/dse_eval.log)"; exit 1; }
CUDA_VISIBLE_DEVICES="" python dse.py report > logs/dse_report.log 2>&1 || S "stage6 DSE report FAILED (logs/dse_report.log)"
S "run_dse.sh: DONE"
