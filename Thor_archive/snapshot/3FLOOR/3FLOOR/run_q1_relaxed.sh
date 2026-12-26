#!/bin/bash
# Q1 timing under the relaxed latency rule (user decision 2026-12-04 14:50): other processes may be resident on GPU1
# if they show SM 0 % during each measured block (q1_timing.py --relaxed). Allocator capped at 10 GiB so a resident
# job at its memory peak (sbkim qm_build, up to ~35.5 GB of 48 GB) is not pushed into OOM.
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
S "Q1 (relaxed rule): start; idle gate (util<=10%, free>=16 GB) then measure, mem cap 10 GiB"
python -u q1_timing.py --relaxed --mem-cap-gib 10 --wait-min 720 > logs/q1_timing_relaxed.log 2>&1 || S "Q1 timing FAILED (logs/q1_timing_relaxed.log)"
CUDA_VISIBLE_DEVICES="" python summary.py > /dev/null 2>&1
S "run_q1_relaxed.sh: DONE"
