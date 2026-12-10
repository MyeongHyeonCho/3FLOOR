#!/bin/bash
# User request 12-06 20:40: GR00T-LIBERO DiTPA-tau ladder (rule A, tau lowered step by step, fit_tau_ext.py):
#   tau 0.96 {1} | 0.935-0.875 {1,3} (plan main, ditpa_dtau0900_A) | 0.87 {1,2} | 0.77 {1,2,3}
# all in ONE run with a fresh dense per episode (same process / GPU), so every map shares the same dense.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
CONDS="dense ditpa_dtau0960_A ditpa_dtau0900_A ditpa_dtau0870_A ditpa_dtau0770_A"
W=$D/work/gr00t-libero/tau_ladder OUT=$D/results/gr00t-libero/tau/closed_loop_ladder
summary(){ $PY3 -c "
import csv; r=list(csv.DictReader(open('$1/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={(format(float(x['mcnemar_exact_p']), '.3f')) if x['mcnemar_exact_p'] else '-'})\" for x in r))"; }
[ -d $W/units ] || $PY3 th_ditpa.py --pair gr00t-libero --work $W --make-units eval --conditions $CONDS > /dev/null
S "exp5 tau gr00t-libero ladder (user request): pool start ($(ls $W/units | wc -l) episodes x $CONDS)"
$PY3 -u pool.py --work $W --name gr00t-libero_tau_ladder --need-gib 10 --max-per-gpu 6 --stagger 40 -- \
    $D/run_th_worker.sh gr00t-libero $W --maps $D/maps/gr00t-libero/tau_ladder_run > logs/pool_gr00t-libero_tau_ladder.log 2>&1 \
  || { S "exp5 tau gr00t-libero ladder: pool FAILED"; exit 1; }
$PY3 report.py --pair gr00t-libero --eval $W --out $OUT --conds $CONDS > logs/report_gr00t-libero_tau_ladder.log 2>&1 \
  || { S "exp5 tau gr00t-libero ladder: report FAILED"; exit 1; }
S "exp5 tau gr00t-libero ladder: DONE $(summary $OUT)"
