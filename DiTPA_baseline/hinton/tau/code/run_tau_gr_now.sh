#!/bin/bash
# User request 12-06 19:45: Xiaomi sweep stopped, GR00T-LIBERO DiTPA-tau closed loop started now, in parallel with pi0.5
# (run_tau.sh would start it only after the pi0.5 pool is drained). Same work dir and conditions as run_tau.sh gr_tau;
# a private copy of the maps (tau_eval_run) so that gr_tau's later tau_eval_maps.py (rmtree + copy of tau_eval) cannot
# race with worker start-up. gr_tau later finds the units, its pool claims whatever is left, then it writes the report.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
W=$D/work/gr00t-libero/tau OUT=$D/results/gr00t-libero/tau/closed_loop
[ -d $W/units ] || $PY3 th_ditpa.py --pair gr00t-libero --work $W --make-units eval --conditions dense ditpa_dtau0900_A > /dev/null
S "exp5 tau gr00t-libero (early, user request): pool start ($(ls $W/units | wc -l) episodes x dense ditpa_dtau0900_A)"
$PY3 -u pool.py --work $W --name gr00t-libero_tau_now --need-gib 10 --max-per-gpu 6 --stagger 40 -- \
    $D/run_th_worker.sh gr00t-libero $W --maps $D/maps/gr00t-libero/tau_eval_run > logs/pool_gr00t-libero_tau_now.log 2>&1 \
  || { S "exp5 tau gr00t-libero (early): pool FAILED"; exit 1; }
$PY3 report.py --pair gr00t-libero --eval $W --out $OUT --conds dense ditpa_dtau0900_A > logs/report_gr00t-libero_tau_now.log 2>&1 \
  || { S "exp5 tau gr00t-libero (early): report FAILED"; exit 1; }
S "exp5 tau gr00t-libero (early): pool finished, report written (run_tau.sh gr_tau reports again later)"
