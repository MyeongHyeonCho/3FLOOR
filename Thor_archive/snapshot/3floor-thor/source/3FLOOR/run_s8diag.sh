#!/bin/bash
# Stage 8 diag (items 2-3 evaluation) on GPU0 (memory-only gate, 10 GiB cap; user policy 2026-12-04 evening).
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
S "run_s8diag.sh: START (stage 8 items 2-3: train-20 S/M/P/L + c=1 maps, c=1 maps on test; GPU0)"
( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_IGNORE_UTIL=1 EXP2_MEM_CAP_GIB=10; python -u stage8.py diag ) > logs/s8diag.log 2>&1 \
  && S "run_s8diag.sh: DONE" || S "run_s8diag.sh: FAILED (logs/s8diag.log)"
