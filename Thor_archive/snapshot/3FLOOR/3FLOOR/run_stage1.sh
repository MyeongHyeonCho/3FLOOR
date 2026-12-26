#!/bin/bash
# Stage 1 observation collection (each episode waits for an idle GPU1 via gpu_gate). Do not edit while running.
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd /home/tykim/pi05_attn_reuse_project/exp2_module_reuse
python -u collect_obs.py > logs/stage1_collect.log 2>&1
echo "[$(date '+%m-%d %H:%M:%S')] run_stage1.sh exit=$?" >> STATUS
