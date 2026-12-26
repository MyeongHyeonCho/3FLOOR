#!/bin/bash
# Stage 7 (user plan 2026-12-04): granularity ladder (A) + selection-rule ablation (B) + SR re-check (C) + Thor maps (D).
# Starts after the stage-6 DSE (PID $1). GPU1, gated per unit / per config (gpu_gate), eager. SUMMARY.md after A, B, C.
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "stage7 ladder: queued after stage-6 DSE (PID $W)"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
summ(){ CPU summary.py > /dev/null 2>&1; }
summ
S "stage7 ladder: START (sens P/L -> A offline -> B offline -> SR)"
python -u ladder.py sens > logs/ladder_sens.log 2>&1 || { S "stage7 sens FAILED (logs/ladder_sens.log)"; exit 1; }
python -u ladder.py offline A > logs/ladder_A.log 2>&1 || { S "stage7 A offline FAILED (logs/ladder_A.log)"; exit 1; }
CPU ladder.py report A > logs/ladder_reportA.log 2>&1 || { S "stage7 A report FAILED (logs/ladder_reportA.log)"; exit 1; }
CPU ladder.py thor > logs/ladder_thor.log 2>&1 || S "stage7 D thor maps FAILED (logs/ladder_thor.log)"
summ; S "stage7 A: DONE (results/ladder/report_A.json, figs/ladder_A.png; SUMMARY.md updated)"
python -u ladder.py offline B > logs/ladder_B.log 2>&1 || { S "stage7 B offline FAILED (logs/ladder_B.log)"; exit 1; }
CPU ladder.py report B > logs/ladder_reportB.log 2>&1 || { S "stage7 B report FAILED (logs/ladder_reportB.log)"; exit 1; }
summ; S "stage7 B: DONE (results/ladder/report_B.json, figs/ladder_B.png; SUMMARY.md updated)"
CFGS=$(CPU ladder.py srconfigs 2> logs/ladder_srconfigs.log | tail -1)
[ -f configs_ladder/selection.json ] || { S "stage7 C srconfigs FAILED (logs/ladder_srconfigs.log)"; exit 1; }
S "stage7 C: SR set $(CPU -c "import json;d=json.load(open('configs_ladder/selection.json'));print(d['order'], 'same outputs as existing runs:', d['same_as'], 'to run:', d['run'])")"
if [ -n "$CFGS" ]; then python -u rollout_eval.py $CFGS --out results/ladder_sr > logs/ladder_sr.log 2>&1 || S "stage7 C SR FAILED (logs/ladder_sr.log)"; fi
CPU ladder.py srreport > logs/ladder_srreport.log 2>&1 || S "stage7 C srreport FAILED (logs/ladder_srreport.log)"
summ; S "run_ladder.sh: DONE"
