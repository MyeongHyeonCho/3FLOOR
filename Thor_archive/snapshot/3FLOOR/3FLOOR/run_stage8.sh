#!/bin/bash
# Stage 8 (user plan 2026-12-04 ~23:40, items 2-6). Starts after run_s8diag.sh.
#  chain A (GPU0, memory-only gate + 10 GiB cap): judge (CPU) -> improvement round (1 or 2 by the pre-set rule) -> one test eval
#  chain B (GPU1, util <= 10 % and free >= 10 GB; starts after the N7_s600 SR process 323387 ends): new 10-step pool on
#           inits not used by the offline split -> per-call single-cell sensitivity on 140 pool calls -> tail maps -> one test eval
#  then tail analysis + report (CPU) and SUMMARY.md.
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
G1(){ ( use_gpu 1 > /dev/null; export EXP2_GPU=1; python -u "$@" ); }
G0(){ ( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_IGNORE_UTIL=1 EXP2_MEM_CAP_GIB=10; python -u "$@" ); }
until grep -q "run_s8diag.sh: \(DONE\|FAILED\)" STATUS; do sleep 20; done
grep -q "run_s8diag.sh: DONE" STATUS || { S "run_stage8.sh: diag not DONE, stop"; exit 1; }
S "run_stage8.sh: START (chain A on GPU0: judge -> improvement; chain B on GPU1 after N7_s600: pool -> pool sens -> tail maps)"
chainA(){
  CPU stage8.py judge > logs/s8judge.log 2>&1 || { S "stage8 judge FAILED (logs/s8judge.log)"; return 1; }
  G0 stage8.py improve > logs/s8improve.log 2>&1 || { S "stage8 improve FAILED (logs/s8improve.log)"; return 1; }
  S "stage8 chain A: DONE"
}
chainB(){
  while kill -0 323387 2>/dev/null; do sleep 30; done
  G1 stage8.py pool > logs/s8pool.log 2>&1 || { S "stage8 pool FAILED (logs/s8pool.log)"; return 1; }
  G1 stage8.py poolsens > logs/s8poolsens.log 2>&1 || { S "stage8 pool sens FAILED (logs/s8poolsens.log)"; return 1; }
  G1 stage8.py tailmaps > logs/s8tailmaps.log 2>&1 || { S "stage8 tail maps FAILED (logs/s8tailmaps.log)"; return 1; }
  S "stage8 chain B: DONE"
}
chainA & pa=$!
chainB & pb=$!
wait $pa; wait $pb
CPU stage8.py tail > logs/s8tail.log 2>&1 || S "stage8 tail analysis FAILED (logs/s8tail.log)"
CPU stage8.py report > logs/s8report.log 2>&1 || S "stage8 report FAILED (logs/s8report.log)"
CPU summary.py > /dev/null 2>&1
S "run_stage8.sh: DONE"
