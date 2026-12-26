#!/bin/bash
# After the Q1 timing run (PID $1) ends, check the exact options of thor/pi05_reuse_map.py on GPU1 (gated, eager +
# one compile check, no timing). Waits on the explicit PID (pgrep -f would match the launching shell).
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "exact-opts check: waiting for Q1 run (PID $W) to finish"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D/thor
python -u check_exact_opts.py > $D/logs/exact_opts_check.log 2>&1 || S "exact-opts check FAILED (logs/exact_opts_check.log)"
S "run_exact_check.sh: DONE"
