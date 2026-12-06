#!/bin/bash
# exp5 sweep (option A): every reusable-step count n for each pair. Each unit = one episode with a fresh dense plus the
# new DiTPA maps, in one process / GPU (episode-major), work/<pair>/sweep. Existing eval results are kept unchanged.
# Order (user, 12-06): gr00t-libero -> gr00t-robocasa -> pi-libero -> xiaomi-robocasa, both GPUs. The next pool starts
# as soon as the previous one has no unclaimed unit left, so the GPUs do not idle during a pool's tail.
# Then: pi0.5 B / D on the new maps (GPU0), sweep summary + dense-rerun noise, README, export, commit (no push).
D=${PROJECT_ROOT}/exp5_ditpa
R=${HOME}/git/3FLOOR
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
unclaimed(){ $PY3 -c "
import sys, pathlib; sys.path.insert(0, '$D'); import pool
w = pathlib.Path('$1'); live = pool.claimed_live(w)
print(sum(1 for u in pool.pending(w) if u not in live))"; }
wait_drained(){ # $1 work dir, $2 pid of that pair's chain
  sleep 120
  while kill -0 $2 2>/dev/null && [ "$(unclaimed $1)" -gt 0 ]; do sleep 30; done; }
summary(){ $PY3 -c "
import csv; r=list(csv.DictReader(open('$1/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={(format(float(x['mcnemar_exact_p']), '.3f')) if x['mcnemar_exact_p'] else '-'})\" for x in r))"; }

th_chain(){ # PAIR NEED CONDS...
  local P=$1 NEED=$2; shift 2
  local W=$D/work/$P/sweep OUT=$D/results/$P/sweep
  S "exp5 sweep $P: pool start ($(ls $W/units | wc -l) episodes x $*)"
  $PY3 -u pool.py --work $W --name ${P}_sweep --need-gib $NEED --max-per-gpu 5 --stagger 60 -- \
      $D/run_th_worker.sh $P $W --maps $D/maps/$P > logs/pool_${P}_sweep.log 2>&1 || { S "exp5 sweep $P: pool FAILED"; return 1; }
  $PY3 report.py --pair $P --eval $W --out $OUT --conds "$@" > logs/report_${P}_sweep.log 2>&1 \
    || { S "exp5 sweep $P: report FAILED (logs/report_${P}_sweep.log)"; return 1; }
  S "exp5 sweep $P: DONE $(summary $OUT)"; }

pi_chain(){
  local W=$D/work/pi05/sweep OUT=$D/results/pi-libero/sweep CONDS="dense ditpa_d10 ditpa_d30 ditpa_d50 ditpa_d60 ditpa_d70 ditpa_d80 ditpa_d90"
  S "exp5 sweep pi-libero: pool start (130 episodes x $CONDS)"
  ( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D; PY=$(which python)
    $PY -u pool.py --work $W --name pi05_sweep --need-gib 12 --max-per-gpu 5 --stagger 45 -- \
        $PY -u $D/pi05_worker.py --work $W --maps $D/maps/pi-libero > logs/pool_pi05_sweep.log 2>&1 ) \
    || { S "exp5 sweep pi-libero: pool FAILED"; return 1; }
  $PY3 report.py --pair pi-libero --eval $W --out $OUT --conds $CONDS > logs/report_pi05_sweep.log 2>&1 \
    || { S "exp5 sweep pi-libero: report FAILED (logs/report_pi05_sweep.log)"; return 1; }
  S "exp5 sweep pi-libero: DONE $(summary $OUT)"
  # B and D on all maps, GPU0 (the GPU of the earlier D and check_b_g0); outputs separate from the frozen ones
  ( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D; PY=$(which python)
    while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 15500 ]; do sleep 30; done
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 EXP2_MEM_CAP_GIB=14
    $PY -u check_b_pi05.py --calib $D/work/pi05/calib --maps $D/maps/pi-libero --out $D/results/pi-libero/sweep/check_b_g0.json \
        > logs/check_b_pi05_sweep.log 2>&1 \
      && S "exp5 sweep pi05 B (GPU0, all maps): $($PY3 -c "import json;d=json.load(open('$D/results/pi-libero/sweep/check_b_g0.json'));print('all bit-exact' if d['all_bit_exact'] else 'NOT bit-exact', len(d['calls']), 'calls,', len(d['maps']), 'maps')")" \
      || S "exp5 sweep pi05 B: FAILED (logs/check_b_pi05_sweep.log)"
    $PY -u offline_d_pi05.py --maps $D/maps/pi-libero --out $D/results/pi-libero/sweep/offline_d.json > logs/offline_d_pi05_sweep.log 2>&1 \
      && S "exp5 sweep pi05 D: $($PY3 -c "
import json; c=json.load(open('$D/results/pi-libero/sweep/offline_d.json'))['conditions']
print(' | '.join(f\"{k} med {v['median']:.2e}\" for k,v in c.items()))")" \
      || S "exp5 sweep pi05 D: FAILED (logs/offline_d_pi05_sweep.log)" ); }

S "exp5 sweep: start (order gr00t-libero -> gr00t-robocasa -> pi-libero -> xiaomi-robocasa; fresh dense + new n per episode)"
th_chain gr00t-libero 10 dense ditpa_d75 & C1=$!
wait_drained $D/work/gr00t-libero/sweep $C1
th_chain gr00t-robocasa 10 dense ditpa_d75 & C2=$!
wait_drained $D/work/gr00t-robocasa/sweep $C2
pi_chain & C3=$!
wait_drained $D/work/pi05/sweep $C3
th_chain xiaomi-robocasa 15 dense ditpa_d60 ditpa_d80 & C4=$!
wait $C1 $C2 $C3 $C4
S "exp5 sweep: all pools finished"
$PY3 sweep_summary.py > logs/sweep_summary.log 2>&1 && S "exp5 sweep summary: $(tail -1 logs/sweep_summary.log | cut -c1-600)" \
  || S "exp5 sweep summary FAILED (logs/sweep_summary.log)"
$PY3 write_readme.py > logs/sweep_export.log 2>&1 && $PY3 export_3floor.py >> logs/sweep_export.log 2>&1 \
  || { S "exp5 sweep export FAILED (logs/sweep_export.log)"; exit 1; }
cd $R
[ "$(git branch --show-current)" = ditpa-baseline-hinton ] || { S "exp5 sweep export: 3FLOOR not on ditpa-baseline-hinton, not committed"; exit 1; }
git add DiTPA_baseline
git diff --cached --quiet && { S "exp5 sweep export: nothing new to commit"; exit 0; }
SUM=$(cd $D && $PY3 -c "
import csv, pathlib
for p in ('gr00t-libero','gr00t-robocasa','pi-libero','xiaomi-robocasa'):
    f = pathlib.Path('results')/p/'sweep'/'summary.csv'
    if f.exists():
        r = list(csv.DictReader(f.open()))
        print(f'- {p}: ' + ', '.join(f\"{x['condition']} {x['success']}/{x['episodes']}\" for x in r))
    else:
        print(f'- {p}: not finished')")
git commit -q -F - <<EOF
Add Hinton DiTPA S2 sweep over every reusable-step count

Each episode reran dense together with the new schedules in one process on
one GPU (earlier eval results unchanged). Closed-loop success:
$SUM

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
S "exp5 sweep export: committed $(git log --oneline -1) on ditpa-baseline-hinton (not pushed)"
