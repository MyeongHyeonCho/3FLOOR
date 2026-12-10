#!/bin/bash
# User request 12-06 21:00: pi0.5 DiTPA-tau ladder so that the orange (tau) points cover every saving like the blue line.
# Rule A D_tau at the highest tau that first gives each reuse count (fit_tau_ext.py, tau 0.500-0.995):
#   20% tau0.990 {1,3} | 30% tau0.985 {1,3,5} | 70% tau0.905 {1,2,3,4,6,7,9} | 80% tau0.830 {1,2,3,4,5,7,8,9}
#   90% tau0.535 {1..9} (= existing n=9). 40/50/60% were run in work/pi05/tau. One fresh dense per episode, same GPU.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
CONDS="ditpa_dtau0990_A ditpa_dtau0985_A ditpa_dtau0905_A ditpa_dtau0830_A ditpa_dtau0535_A"
W=$D/work/pi05/tau_ladder OUT=$D/results/pi-libero/tau/closed_loop_ladder
summary(){ $PY3 -c "
import csv; r=list(csv.DictReader(open('$1/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={(format(float(x['mcnemar_exact_p']), '.3f')) if x['mcnemar_exact_p'] else '-'})\" for x in r))"; }
[ -d $W/units ] || $PY3 make_units.py eval $W dense $CONDS > /dev/null
S "exp5 tau pi-libero ladder (user request): pool start ($(ls $W/units | wc -l) episodes x dense $CONDS)"
( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D; PY=$(which python)
  $PY -u pool.py --work $W --name pi05_tau_ladder --need-gib 12 --max-per-gpu 5 --stagger 40 -- \
      $PY -u $D/pi05_worker.py --work $W --maps $D/maps/pi-libero/tau_ladder_run > logs/pool_pi05_tau_ladder.log 2>&1 ) \
  || { S "exp5 tau pi-libero ladder: pool FAILED"; exit 1; }
$PY3 report.py --pair pi-libero --eval $W --out $OUT --conds dense $CONDS > logs/report_pi05_tau_ladder.log 2>&1 \
  || { S "exp5 tau pi-libero ladder: report FAILED"; exit 1; }
S "exp5 tau pi-libero ladder: DONE $(summary $OUT)"
