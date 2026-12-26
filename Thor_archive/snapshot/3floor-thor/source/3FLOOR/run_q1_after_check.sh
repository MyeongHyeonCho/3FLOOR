#!/bin/bash
# Re-run the Q1 desktop-reference timing (relaxed rule) after the exact-opts check (PID $1) finishes.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
if [ -n "$W" ]; then while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
echo "[$(date '+%m-%d %H:%M:%S')] Q1: restarting desktop-reference timing after exact-opts check" >> $D/STATUS
exec bash $D/run_q1_relaxed.sh
