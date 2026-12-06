#!/bin/bash
# Continuation of run_th.sh after its calibration pool, WITHOUT the pre-eval conformance step (its wait_mem threshold
# starves while other pools share the GPUs, which would hold back the eval pool). Conformance runs after the eval
# instead, on episodes the eval ran on each GPU (conf_post.sh, started below).
#   run_th_post_calib.sh PAIR "N1 N2" NEED_GIB CALIB_POOL_PID
PAIR=$1; NS=$2; NEED=${3:-10}; CPID=$4
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
W=$D/work/$PAIR; M=$D/maps/$PAIR; OUT=$D/results/$PAIR; PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
case $PAIR in
  gr00t-*) STEPS=4; LAYERS=32;;
  xiaomi-robocasa) STEPS=5; LAYERS=36;;
  *) echo "unknown pair $PAIR"; exit 2;;
esac
mkdir -p $M $OUT
[ -n "$CPID" ] && while kill -0 $CPID 2>/dev/null; do sleep 30; done
[ $(ls $W/calib/done | wc -l) -ge $(ls $W/calib/units | wc -l) ] || { S "exp5 $PAIR A: calibration FAILED/incomplete"; exit 1; }
S "exp5 $PAIR A: calibration done ($(ls $W/calib/done | wc -l) episodes)"
$PY3 fit_ditpa.py --pair $PAIR --steps $STEPS --layers $LAYERS --calib $W/calib/out --maps $M --n $NS > logs/fit_$PAIR.log 2>&1 \
  || { S "exp5 $PAIR A: fit FAILED (logs/fit_$PAIR.log)"; exit 1; }
CONDS=$(ls $M | grep -E "^ditpa_d[0-9]+\.json$" | sed 's/\.json//' | sort -t d -k3 -nr | tr '\n' ' ')
SUM=$($PY3 -c "
import json; d=json.load(open('$M/ditpa_fit_$PAIR.json'))
print('; '.join(f\"{k}: steps {v['chosen_steps']} (candidates {v['candidates']}, tau {v['tau']:.5f}), {v['reused_cells']} cells\" for k,v in d['maps'].items()))")
S "THOR_SCHEDULE_READY $PAIR: $(for c in $CONDS; do printf '%s ' $M/$c.json; done)-- $SUM"
printf '\n## %s schedule (%s)\nTHOR_SCHEDULE_READY: %s\n%s\n' $PAIR "$(date '+%m-%d %H:%M')" "$(for c in $CONDS; do printf '`%s` ' $M/$c.json; done)" "$SUM" >> SUMMARY.md
# ---- C
$PY3 th_ditpa.py --pair $PAIR --work $W/eval --make-units eval --conditions dense $CONDS > /dev/null
S "exp5 $PAIR C: eval pool start ($(ls $W/eval/units | wc -l) episodes x dense $CONDS)"
$PY3 -u pool.py --work $W/eval --name ${PAIR}_eval --need-gib $NEED --max-per-gpu 5 --stagger 60 -- \
    $D/run_th_worker.sh $PAIR $W/eval --maps $M > logs/pool_${PAIR}_eval.log 2>&1 || { S "exp5 $PAIR C: eval FAILED"; exit 1; }
$PY3 report.py --pair $PAIR --eval $W/eval --out $OUT --conds dense $CONDS > logs/report_$PAIR.log 2>&1 \
  || S "exp5 $PAIR C: report FAILED (logs/report_$PAIR.log)"
S "exp5 $PAIR C: DONE $($PY3 -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'})\" for x in r))")"
S "exp5 $PAIR: ALL DONE"
bash $D/conf_post.sh $PAIR $NEED > logs/conf_post_$PAIR.log 2>&1
