#!/bin/bash
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
echo "[$(date '+%m-%d %H:%M:%S')] stage9b GPU0 worker restarted by Claude (gate policy 19:50: memory-only on both GPUs, GATE_POLICY.json)" >> STATUS
( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_MEM_CAP_GIB=10; python -u stage9b.py worker ) > logs/s9b_worker_g0b.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] stage9b GPU0 worker (restarted) exit $?" >> STATUS
