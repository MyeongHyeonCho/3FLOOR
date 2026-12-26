#!/bin/bash
# Stage 5 threshold sweep: offline action MSE (all families) -> pre-registered SR set (S3/S2/S1 + chosen reuse map at
# 70/80/90 %) -> SR report with the optimal-point rule. GPU1, gated per unit / per config, eager.
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
S "stage5 sweep: START (offline action MSE, then closed-loop SR)"
python -u sweep.py offline > logs/sweep_offline.log 2>&1 || { S "stage5 sweep offline FAILED (logs/sweep_offline.log)"; exit 1; }
CUDA_VISIBLE_DEVICES="" python sweep.py report > logs/sweep_report.log 2>&1 || { S "stage5 sweep report FAILED"; exit 1; }
CFGS=$(CUDA_VISIBLE_DEVICES="" python sweep.py srconfigs 2>/dev/null | tail -1)
S "stage5 sweep: offline done; SR configs: $(cd configs_sweep && python -c "import json;print(json.load(open('selection.json'))['order'])")"
python -u rollout_eval.py $CFGS --out results/sweep_sr > logs/sweep_sr.log 2>&1 || S "stage5 sweep SR FAILED (logs/sweep_sr.log)"
CUDA_VISIBLE_DEVICES="" python sweep.py srreport > logs/sweep_srreport.log 2>&1
CUDA_VISIBLE_DEVICES="" python summary.py > /dev/null 2>&1
S "run_sweep.sh: DONE"
