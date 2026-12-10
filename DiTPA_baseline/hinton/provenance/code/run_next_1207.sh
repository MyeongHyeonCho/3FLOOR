#!/bin/bash
# User 12-07 11:15 ("돌릴 거 쭉쭉 돌려줘"): the two runs left open, chained on both GPUs.
#  1. GR00T-RoboCasa DiTPA-tau ladder in ONE run (fresh dense per episode, same process / GPU), like the GR00T-LIBERO ladder:
#     tau 0.96 {1} | 0.935-0.865 {1,3} (main, ditpa_dtau0900_A) | 0.86 {1,2} | 0.72 {1,2,3}. 240 episodes x 5 conditions.
#  2. Xiaomi-RoboCasa sweep resume (stopped 12-06 19:47 at 113/240): remaining 127 episodes x dense ditpa_d60 ditpa_d80,
#     same work dir and pool as run_sweep.sh. The 5 units that had only a dense output were moved to
#     work/xiaomi-robocasa/sweep/partial_dense_before_resume_1207 so they rerun whole on one GPU.
# Pool 2 starts when pool 1 has no unclaimed unit left. Export / commit / push is done separately afterwards.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
unclaimed(){ $PY3 -c "
import sys, pathlib; sys.path.insert(0, '$D'); import pool
w = pathlib.Path('$1'); live = pool.claimed_live(w)
print(sum(1 for u in pool.pending(w) if u not in live))"; }
wait_drained(){ sleep 120; while kill -0 $2 2>/dev/null && [ "$(unclaimed $1)" -gt 0 ]; do sleep 30; done; }
summary(){ $PY3 -c "
import csv; r=list(csv.DictReader(open('$1/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={(format(float(x['mcnemar_exact_p']), '.3f')) if x['mcnemar_exact_p'] else '-'}, gpu_mismatch={x.get('gpu_mismatched_pairs','')})\" for x in r))"; }

rc_ladder(){
  local CONDS="dense ditpa_dtau0960_A ditpa_dtau0900_A ditpa_dtau0860_A ditpa_dtau0720_A"
  local W=$D/work/gr00t-robocasa/tau_ladder OUT=$D/results/gr00t-robocasa/tau/closed_loop_ladder
  [ -d $W/units ] || $PY3 th_ditpa.py --pair gr00t-robocasa --work $W --make-units eval --conditions $CONDS > /dev/null
  S "exp5 tau gr00t-robocasa ladder (user request 12-07): pool start ($(ls $W/units | wc -l) episodes x $CONDS)"
  $PY3 -u pool.py --work $W --name gr00t-robocasa_tau_ladder --need-gib 10 --max-per-gpu 6 --stagger 45 -- \
      $D/run_th_worker.sh gr00t-robocasa $W --maps $D/maps/gr00t-robocasa/tau_ladder_run > logs/pool_gr00t-robocasa_tau_ladder.log 2>&1 \
    || { S "exp5 tau gr00t-robocasa ladder: pool FAILED"; return 1; }
  $PY3 report.py --pair gr00t-robocasa --eval $W --out $OUT --conds $CONDS > logs/report_gr00t-robocasa_tau_ladder.log 2>&1 \
    || { S "exp5 tau gr00t-robocasa ladder: report FAILED"; return 1; }
  S "exp5 tau gr00t-robocasa ladder: DONE $(summary $OUT)"; }

xr_sweep(){
  local P=xiaomi-robocasa W=$D/work/xiaomi-robocasa/sweep OUT=$D/results/xiaomi-robocasa/sweep
  S "exp5 sweep $P (resume, user request 12-07): pool start ($(ls $W/done | wc -l)/$(ls $W/units | wc -l) done; dense ditpa_d60 ditpa_d80)"
  $PY3 -u pool.py --work $W --name ${P}_sweep --need-gib 15 --max-per-gpu 5 --stagger 60 -- \
      $D/run_th_worker.sh $P $W --maps $D/maps/$P > logs/pool_${P}_sweep_resume.log 2>&1 || { S "exp5 sweep $P: pool FAILED"; return 1; }
  $PY3 report.py --pair $P --eval $W --out $OUT --conds dense ditpa_d60 ditpa_d80 > logs/report_${P}_sweep.log 2>&1 \
    || { S "exp5 sweep $P: report FAILED (logs/report_${P}_sweep.log)"; return 1; }
  S "exp5 sweep $P: DONE $(summary $OUT)"; }

S "exp5 next 12-07: start (gr00t-robocasa tau ladder -> xiaomi sweep resume)"
rc_ladder & C1=$!
wait_drained $D/work/gr00t-robocasa/tau_ladder $C1
xr_sweep & C2=$!
wait $C1; R1=$?; wait $C2; R2=$?
S "exp5 next 12-07: all pools finished (ladder rc $R1, xiaomi sweep rc $R2); export/commit pending"
