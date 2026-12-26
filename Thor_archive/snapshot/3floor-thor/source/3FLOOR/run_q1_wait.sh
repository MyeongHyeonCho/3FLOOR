#!/bin/bash
# Q1 timing needs GPU1 with no other process (latency rule). After PID $1, wait up to 12 h for that, then measure.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
S "Q1: waiting up to 12 h for GPU1 without other processes"
python -u q1_timing.py --wait-min 720 > logs/q1_timing_wait.log 2>&1 || S "Q1 timing FAILED (logs/q1_timing_wait.log)"
python summary.py > /dev/null 2>&1
S "run_q1_wait.sh: DONE"
