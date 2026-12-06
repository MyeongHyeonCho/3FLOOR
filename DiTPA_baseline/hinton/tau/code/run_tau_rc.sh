#!/bin/bash
# User request 12-06 20:15: GR00T-RoboCasa DiTPA-tau main condition {1,3} closed loop (plan: "if time is left").
# Same unit layout as the earlier exp5 RoboCasa eval (240 episodes), fresh dense + ditpa_dtau0900_A per episode on one GPU.
# Private copy of the maps (tau_eval_run). Not waited on by run_tau.sh: export + commit after it finishes.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
W=$D/work/gr00t-robocasa/tau OUT=$D/results/gr00t-robocasa/tau/closed_loop
[ -d $W/units ] || $PY3 th_ditpa.py --pair gr00t-robocasa --work $W --make-units eval --conditions dense ditpa_dtau0900_A > /dev/null
S "exp5 tau gr00t-robocasa (user request): pool start ($(ls $W/units | wc -l) episodes x dense ditpa_dtau0900_A)"
$PY3 -u pool.py --work $W --name gr00t-robocasa_tau --need-gib 10 --max-per-gpu 6 --stagger 45 -- \
    $D/run_th_worker.sh gr00t-robocasa $W --maps $D/maps/gr00t-robocasa/tau_eval_run > logs/pool_gr00t-robocasa_tau.log 2>&1 \
  || { S "exp5 tau gr00t-robocasa (rc): pool FAILED"; exit 1; }
$PY3 report.py --pair gr00t-robocasa --eval $W --out $OUT --conds dense ditpa_dtau0900_A > logs/report_gr00t-robocasa_tau.log 2>&1 \
  || { S "exp5 tau gr00t-robocasa (rc): report FAILED"; exit 1; }
S "exp5 tau gr00t-robocasa (rc): pool finished, report written (robocasa closed loop is not part of run_tau.sh; export + commit separately)"
