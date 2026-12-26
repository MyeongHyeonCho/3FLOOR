#!/bin/bash
# After run_chain.sh (PID $1) exits: re-check the fixed Thor wrapper under torch.compile (gated on idle GPU1), then
# refresh SUMMARY. Do not edit while running.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "run_after_chain.sh: waiting for chain pid $W"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
python -u thor/check_wrapper.py --compile --map thor/maps/M_40.json --out results/thor_wrapper_check_v2.json > logs/compile_check_v2.log 2>&1 \
  && S "compile check v2 done (results/thor_wrapper_check_v2.json)" || S "compile check v2 FAILED (logs/compile_check_v2.log)"
python summary.py > /dev/null 2>&1
S "run_after_chain.sh: DONE"
