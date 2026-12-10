#!/bin/bash
# exp5 chain for a teammate-runner pair (DiTPA S2 baseline): calibration pool -> fit -> THOR_SCHEDULE_READY ->
# conformance (serial worker per GPU) -> eval pool (dense + maps, episode-major, both GPUs) -> report.
#   setsid nohup bash run_th.sh PAIR "N1 N2" NEED_GIB > logs/run_th_PAIR.log 2>&1 &
PAIR=$1; NS=$2; NEED=${3:-10}
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
W=$D/work/$PAIR; M=$D/maps/$PAIR; OUT=$D/results/$PAIR
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
case $PAIR in   # runner.py SPECS
  gr00t-*) STEPS=4; LAYERS=32;;
  xiaomi-robocasa) STEPS=5; LAYERS=36;;
  *) echo "unknown pair $PAIR"; exit 2;;
esac
G(){ local g=$1; shift
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1) \
      EXP5_GPU=$g EXP5_MEM_CAP_GIB=$((NEED+4)); "$@" ); }
wait_mem(){ while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $2 ]; do sleep 30; done; }
mkdir -p $M $OUT
# ---- A
$PY3 th_ditpa.py --pair $PAIR --work $W/calib --make-units calib > /dev/null
S "exp5 $PAIR A: calibration pool start ($(ls $W/calib/units | wc -l) dense profile episodes)"
$PY3 -u pool.py --work $W/calib --name ${PAIR}_calib --need-gib $NEED --max-per-gpu 5 --stagger 60 -- \
    $D/run_th_worker.sh $PAIR $W/calib > logs/pool_${PAIR}_calib.log 2>&1 || { S "exp5 $PAIR A: calibration FAILED"; exit 1; }
$PY3 fit_ditpa.py --pair $PAIR --steps $STEPS --layers $LAYERS --calib $W/calib/out --maps $M --n $NS > logs/fit_$PAIR.log 2>&1 \
  || { S "exp5 $PAIR A: fit FAILED (logs/fit_$PAIR.log)"; exit 1; }
CONDS=$(ls $M | grep -E "^ditpa_d[0-9]+\.json$" | sed 's/\.json//' | sort -t d -k3 -nr | tr '\n' ' ')
SUM=$($PY3 -c "
import json; d=json.load(open('$M/ditpa_fit_$PAIR.json'))
print('; '.join(f\"{k}: steps {v['chosen_steps']} (candidates {v['candidates']}, tau {v['tau']:.5f}), {v['reused_cells']} cells\" for k,v in d['maps'].items()))")
S "THOR_SCHEDULE_READY $PAIR: $(for c in $CONDS; do printf '%s ' $M/$c.json; done)-- $SUM"
printf '\n## %s schedule (%s)\nTHOR_SCHEDULE_READY: %s\n%s\n' $PAIR "$(date '+%m-%d %H:%M')" "$(for c in $CONDS; do printf '`%s` ' $M/$c.json; done)" "$SUM" >> SUMMARY.md
MAIN=$(echo $CONDS | cut -d' ' -f1)
# ---- conformance: serial worker per GPU (dense + largest map)
for g in 0 1; do
  $PY3 th_ditpa.py --pair $PAIR --work $W/conf_g$g --make-units conf --conditions dense $MAIN > /dev/null
  wait_mem $g $(( (NEED+4)*1024 ))
  G $g $D/run_th_worker.sh $PAIR $W/conf_g$g --maps $M > logs/conf_${PAIR}_g$g.log 2>&1 &
  sleep 60
done
wait
S "exp5 $PAIR conformance serial runs done ($(ls $W/conf_g0/done | wc -l)+$(ls $W/conf_g1/done | wc -l) of 6 episodes)"
# ---- C
$PY3 th_ditpa.py --pair $PAIR --work $W/eval --make-units eval --conditions dense $CONDS > /dev/null
S "exp5 $PAIR C: eval pool start ($(ls $W/eval/units | wc -l) episodes x dense $CONDS)"
$PY3 -u pool.py --work $W/eval --name ${PAIR}_eval --need-gib $NEED --max-per-gpu 5 --stagger 60 -- \
    $D/run_th_worker.sh $PAIR $W/eval --maps $M > logs/pool_${PAIR}_eval.log 2>&1 || { S "exp5 $PAIR C: eval FAILED"; exit 1; }
$PY3 report.py --pair $PAIR --eval $W/eval --out $OUT --conds dense $CONDS --conf $W/conf_g0 $W/conf_g1 > logs/report_$PAIR.log 2>&1 \
  || S "exp5 $PAIR C: report FAILED (logs/report_$PAIR.log)"
S "exp5 $PAIR C: DONE $($PY3 -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'})\" for x in r))")"
S "exp5 $PAIR: ALL DONE"
