#!/bin/bash
# Replication on unseen init states (libero_10 task 8, init 20-49): base10, S6, M_40, eager, same seed scheme.
# Waits for PID $1 (previous follow-up). Gated per config (gpu_gate). Output: results/stage3_rep/<config>/.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
S "replication: libero_10 task 8 init 20-49 (unseen), base10 / M_40 / S6"
python -u rollout_eval.py configs_stage3/base10.json configs_stage3/M_40.json configs_stage3/S6.json --episodes libero_10:8:20-49 --out results/stage3_rep > logs/replication.log 2>&1 \
  && S "replication DONE" || S "replication FAILED (logs/replication.log)"
python summary.py > /dev/null 2>&1
