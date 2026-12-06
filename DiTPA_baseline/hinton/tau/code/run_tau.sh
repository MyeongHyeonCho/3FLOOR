#!/bin/bash
# exp5 DiTPA-tau (counterpart's plan "DiTPA S2의 유사도 임계값 후보 선정 반영", user go 12-06 18:10).
#   pi0.5 : wait for the state-aware subset measurement (offline MSE of every whole-step map) -> fit_tau -> closed loop
#           (130 ep, dense + D_0.98/0.96/0.94 rule A + main condition, maps equal to existing exp5 maps skipped)
#   GR00T-LIBERO : same after its subset measurement, once the pi0.5 pool has no unclaimed unit (order of the plan)
#   GR00T-RoboCasa : offline tau sweep only (closed loop only if time is left, not started here)
#   then export to 3FLOOR DiTPA_baseline/hinton/tau and commit only (no push; waits until milestone_push.sh has exited
#   so that its final push of the sweep does not carry the tau commit).
D=${PROJECT_ROOT}/exp5_ditpa
R=${HOME}/git/3FLOOR
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
N0=$(wc -l < STATUS)   # only STATUS lines written after this chain started count
wait_line(){ # $1 done pattern, $2 failed pattern
  until tail -n +$((N0+1)) STATUS | grep -q "$1"; do tail -n +$((N0+1)) STATUS | grep -q "$2" && return 1; sleep 60; done; }
unclaimed(){ $PY3 -c "
import sys, pathlib; sys.path.insert(0, '$D'); import pool
w = pathlib.Path('$1'); live = pool.claimed_live(w)
print(sum(1 for u in pool.pending(w) if u not in live))"; }
summary(){ $PY3 -c "
import csv; r=list(csv.DictReader(open('$1/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={(format(float(x['mcnemar_exact_p']), '.3f')) if x['mcnemar_exact_p'] else '-'})\" for x in r))"; }

fit(){ # PAIR
  $PY3 fit_tau.py --pairs $1 > logs/fit_tau_$1.log 2>&1 \
    && S "exp5 tau $1 fit: $(grep -E '^ (rule A|main)' logs/fit_tau_$1.log | tr '\n' ' ' | cut -c1-400)" \
    || { S "exp5 tau $1 fit FAILED (logs/fit_tau_$1.log)"; return 1; }; }

pi_tau(){
  wait_line "exp5 subsets pi05: DONE" "exp5 subsets pi05: FAILED" || { S "exp5 tau pi-libero: subset measurement failed, stop"; return 1; }
  fit pi-libero || return 1
  local CONDS W=$D/work/pi05/tau OUT=$D/results/pi-libero/tau/closed_loop
  CONDS=$($PY3 tau_eval_maps.py pi-libero 2> logs/tau_eval_maps_pi.log | tail -1)
  [ -z "$CONDS" ] && { S "exp5 tau pi-libero: no new map to run (see results/pi-libero/tau/eval_plan.json)"; return 0; }
  [ -d $W/units ] || $PY3 make_units.py eval $W dense $CONDS > /dev/null
  S "exp5 tau pi-libero: pool start (130 episodes x dense $CONDS)"
  ( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D; PY=$(which python)
    $PY -u pool.py --work $W --name pi05_tau --need-gib 12 --max-per-gpu 4 --stagger 45 -- \
        $PY -u $D/pi05_worker.py --work $W --maps $D/maps/pi-libero/tau_eval > logs/pool_pi05_tau.log 2>&1 ) \
    || { S "exp5 tau pi-libero: pool FAILED"; return 1; }
  $PY3 report.py --pair pi-libero --eval $W --out $OUT --conds dense $CONDS > logs/report_pi05_tau.log 2>&1 \
    || { S "exp5 tau pi-libero: report FAILED (logs/report_pi05_tau.log)"; return 1; }
  S "exp5 tau pi-libero: DONE $(summary $OUT)"; }

gr_tau(){
  wait_line "exp5 subsets gr00t-libero: DONE" "exp5 subsets gr00t-libero: pool FAILED" \
    || { S "exp5 tau gr00t-libero: subset measurement failed, stop"; return 1; }
  fit gr00t-libero || return 1
  local CONDS W=$D/work/gr00t-libero/tau OUT=$D/results/gr00t-libero/tau/closed_loop
  CONDS=$($PY3 tau_eval_maps.py gr00t-libero 2> logs/tau_eval_maps_gr.log | tail -1)
  [ -z "$CONDS" ] && { S "exp5 tau gr00t-libero: no new map to run (see results/gr00t-libero/tau/eval_plan.json)"; return 0; }
  [ -d $W/units ] || $PY3 th_ditpa.py --pair gr00t-libero --work $W --make-units eval --conditions dense $CONDS > /dev/null
  S "exp5 tau gr00t-libero: pool start (130 episodes x dense $CONDS)"
  $PY3 -u pool.py --work $W --name gr00t-libero_tau --need-gib 10 --max-per-gpu 4 --stagger 60 -- \
      $D/run_th_worker.sh gr00t-libero $W --maps $D/maps/gr00t-libero/tau_eval > logs/pool_gr00t-libero_tau.log 2>&1 \
    || { S "exp5 tau gr00t-libero: pool FAILED"; return 1; }
  $PY3 report.py --pair gr00t-libero --eval $W --out $OUT --conds dense $CONDS > logs/report_gr00t-libero_tau.log 2>&1 \
    || { S "exp5 tau gr00t-libero: report FAILED (logs/report_gr00t-libero_tau.log)"; return 1; }
  S "exp5 tau gr00t-libero: DONE $(summary $OUT)"; }

S "exp5 tau: start (pi05 -> gr00t-libero closed loop; gr00t-robocasa offline only)"
pi_tau & C1=$!
# GR00T-LIBERO closed loop after the pi0.5 pool has no unclaimed unit left (or pi0.5 had nothing to run / failed)
( until [ -d $D/work/pi05/tau/units ] && [ "$(unclaimed $D/work/pi05/tau)" -eq 0 ]; do
    kill -0 $C1 2>/dev/null || break; sleep 60; done
  gr_tau ) & C2=$!
( wait_line "exp5 subsets gr00t-robocasa: DONE" "exp5 subsets gr00t-robocasa: pool FAILED" && fit gr00t-robocasa ) & C3=$!
wait $C1 $C2 $C3
S "exp5 tau: closed loop and fits finished"
while pgrep -f milestone_push.sh > /dev/null; do sleep 120; done
$PY3 export_tau.py > logs/export_tau.log 2>&1 || { S "exp5 tau export FAILED (logs/export_tau.log)"; exit 1; }
cd $R
[ "$(git branch --show-current)" = ditpa-baseline-hinton ] || { S "exp5 tau: 3FLOOR not on ditpa-baseline-hinton, not committed"; exit 1; }
git add DiTPA_baseline/hinton/tau
git diff --cached --quiet && { S "exp5 tau: nothing new to commit"; exit 0; }
git commit -q -F - <<EOF
Add Hinton DiTPA-tau: similarity-threshold candidates (DiTPA S2, paper rule)

Candidates from the P10 cosine versus the last computed step (Threshold
profile, rules A = cell mean and B = cell minimum), single-skip MSE ranking,
tau sweep 0.900-0.995 with offline MSE, Pareto main condition, and paired
closed-loop success against dense for pi0.5-LIBERO and GR00T-LIBERO.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
S "exp5 tau: committed $(git log --oneline -1 | cut -c1-80) on ditpa-baseline-hinton (not pushed, waiting for user approval)"
