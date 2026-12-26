#!/bin/bash
# After run_after_chain.sh (PID $1): replay discordant stage-3 failures with GIFs (gated), refresh SUMMARY.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
python -u fail_cases.py --n 2 > logs/fail_cases.log 2>&1 && S "discordant failure replays DONE" || S "discordant failure replays FAILED (logs/fail_cases.log)"
python summary.py > /dev/null 2>&1
S "run_after_chain2.sh: DONE"
