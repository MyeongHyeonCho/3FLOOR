#!/bin/bash
# exp3 GR00T N1.7 reuse analysis: bash run_reuse.sh <cmd...>  (GPU0, memory-only gate, allocator cap 10 GiB)
E=${PROJECT_ROOT}/exp3_groot
source ${ENV_ROOT}/env_groot.sh > /dev/null 2>&1
use_gpu 0 > /dev/null
export EXP2_GPU=0 EXP2_MEM_CAP_GIB=10 HF_HUB_OFFLINE=1
cd $GROOT_REPO
for c in "$@"; do
  echo "[$(date '+%m-%d %H:%M:%S')] reuse $c: START" >> $E/STATUS
  $GROOT_SERVER_PY -u $E/groot_reuse.py $c >> $E/logs/reuse_$c.log 2>&1 && echo "[$(date '+%m-%d %H:%M:%S')] reuse $c: DONE" >> $E/STATUS \
    || { echo "[$(date '+%m-%d %H:%M:%S')] reuse $c: FAILED (logs/reuse_$c.log)" >> $E/STATUS; exit 1; }
done
