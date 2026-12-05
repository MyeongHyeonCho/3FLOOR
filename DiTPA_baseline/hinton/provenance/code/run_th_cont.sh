#!/bin/bash
# Continue a run_th.sh chain from its eval pool with a fresh pool process (the old pool had lowered its per-GPU
# worker limit to 1 on admission deferrals). Workers of the old pool keep their claims; claims prevent duplicates.
#   run_th_cont.sh PAIR NEED_GIB
PAIR=$1; NEED=${2:-10}
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
W=$D/work/$PAIR; M=$D/maps/$PAIR; OUT=$D/results/$PAIR; PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
CONDS=$(ls $M | grep -E "^ditpa_d[0-9]+\.json$" | sed 's/\.json//' | sort -t d -k3 -nr | tr '\n' ' ')
S "exp5 $PAIR C: eval pool restarted ($(ls $W/eval/done | wc -l)/$(ls $W/eval/units | wc -l) done)"
$PY3 -u pool.py --work $W/eval --name ${PAIR}_eval2 --need-gib $NEED --max-per-gpu 5 --stagger 60 -- \
    $D/run_th_worker.sh $PAIR $W/eval --maps $M > logs/pool_${PAIR}_eval2.log 2>&1 || { S "exp5 $PAIR C: eval FAILED"; exit 1; }
$PY3 report.py --pair $PAIR --eval $W/eval --out $OUT --conds dense $CONDS --conf $W/conf_g0 $W/conf_g1 > logs/report_$PAIR.log 2>&1 \
  || S "exp5 $PAIR C: report FAILED (logs/report_$PAIR.log)"
S "exp5 $PAIR C: DONE $($PY3 -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'})\" for x in r))")"
S "exp5 $PAIR: ALL DONE"
