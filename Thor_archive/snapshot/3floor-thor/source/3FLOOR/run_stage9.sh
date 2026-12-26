#!/bin/bash
# Stage 9 (user request 2026-12-05 16:40): 1) median-objective maps (MD) -> one test eval; 2) exact greedy on the same
# objective (40 pool calls) -> one test eval. Rules: stage9.py docstring.
# GPU1 first (util <= 10 %, free >= 10 GB). The greedy saves its state every round; if GPU1 stays busy for 10 min (or the
# GPU1 process fails) it resumes on GPU0 (memory-only gate + 10 GiB cap, contended with sbkim's jobs).
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
G1(){ ( use_gpu 1 > /dev/null; export EXP2_GPU=1; python -u "$@" ); }
G0(){ ( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_IGNORE_UTIL=1 EXP2_MEM_CAP_GIB=10; python -u "$@" ); }
S "run_stage9.sh: START (1: MD maps -> test eval; 2: exact greedy, median objective, 40 pool calls -> test eval)"
G1 stage9.py medmaps > logs/s9med.log 2>&1 || { S "stage9 medmaps GPU1 failed -> GPU0"; G0 stage9.py medmaps > logs/s9med_g0.log 2>&1 || S "stage9 medmaps FAILED"; }
CPU stage9.py report > logs/s9report.log 2>&1; CPU summary.py > /dev/null 2>&1
S "stage9 step 1 (MD): DONE (results/stage9/report.md)"
G1 stage9.py greedy --handover-min 10 > logs/s9greedy_g1.log 2>&1
r=$?
if [ $r -ne 0 ]; then
  S "stage9 greedy: GPU1 exit $r -> resume on GPU0 (logs/s9greedy_g1.log)"
  G0 stage9.py greedy > logs/s9greedy_g0.log 2>&1 || { S "stage9 greedy FAILED (logs/s9greedy_g0.log)"; }
fi
CPU stage9.py report > logs/s9report.log 2>&1 || S "stage9 report FAILED (logs/s9report.log)"
CPU summary.py > /dev/null 2>&1
S "run_stage9.sh: DONE"
