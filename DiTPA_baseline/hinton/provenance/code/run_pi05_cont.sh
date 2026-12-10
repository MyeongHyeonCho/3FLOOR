#!/bin/bash
# Continuation of run_pi05.sh from the conformance step (06:3x): run_pi05.sh's GPU1 conformance waited for 16 GB free on
# GPU1 while the GR00T pools take GPU1 slots at 11.5 GB, so it could stall the pi05 eval indefinitely. Here: wait for
# check B and the GPU0 serial conformance (still running, started by run_pi05.sh) -> eval pool -> report -> D ->
# GPU1 serial conformance at the end (>= 13 GB free) -> report again with both conformance sets.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
cd $D
PY=$(which python); W=$D/work/pi05; M=$D/maps/pi-libero; OUT=$D/results/pi-libero
CPU(){ CUDA_VISIBLE_DEVICES="" PYTHONPATH=$D/../exp2_module_reuse $PY "$@"; }
G(){ local g=$1; shift
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1) \
      EXP5_GPU=$g EXP2_MEM_CAP_GIB=14; "$@" ); }
freest(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1; }
wait_mem(){ while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $2 ]; do sleep 30; done; }
for p in "$@"; do while [ -e /proc/$p ]; do sleep 20; done; done     # check B / conf_g0 pids
S "exp5 pi05 conformance (serial, GPU0): $(ls $W/conf_g0/done | wc -l)/4 episodes x dense+ditpa_d40 done; GPU1 serial set moved to the end"
$PY make_units.py eval $W/eval dense ditpa_d40 ditpa_d20 > /dev/null
S "exp5 pi05 C: eval pool start (130 episodes x dense/ditpa_d40/ditpa_d20, both GPUs)"
$PY -u pool.py --work $W/eval --name pi05_eval --need-gib 12 --max-per-gpu 5 --stagger 45 -- \
    $PY -u $D/pi05_worker.py --work $W/eval --maps $M > logs/pool_pi05_eval.log 2>&1 \
  || { S "exp5 pi05 C: eval pool FAILED (logs/pool_pi05_eval.log)"; exit 1; }
rep(){ CPU report.py --pair pi-libero --eval $W/eval --out $OUT --conds dense ditpa_d40 ditpa_d20 --conf "$@" > logs/report_pi05.log 2>&1 \
  || S "exp5 pi05 C: report FAILED (logs/report_pi05.log)"; }
rep $W/conf_g0
S "exp5 pi05 C: DONE $(CPU -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'})\" for x in r))")"
g=$(freest)
G $g $PY -u offline_d_pi05.py --maps $M --out $OUT/offline_d.json > logs/offline_d_pi05.log 2>&1 \
  && S "exp5 pi05 D: $(CPU -c "
import json; d=json.load(open('$OUT/offline_d.json')); c=d['conditions']
print(' | '.join(f\"{k} med {v['median']:.2e} mean {v['mean']:.2e} p90 {v['p90']:.2e}\" for k,v in c.items()), '| D40 win', d.get('ditpa_d40_win_rate'))")" \
  || S "exp5 pi05 D: FAILED (logs/offline_d_pi05.log)"
$PY make_units.py conf $W/conf_g1 dense ditpa_d40 > /dev/null
wait_mem 1 13000
G 1 $PY -u pi05_worker.py --work $W/conf_g1 --maps $M > logs/conf_pi05_g1.log 2>&1
rep $W/conf_g0 $W/conf_g1
S "exp5 pi05 conformance: $(CPU -c "
import json; c=json.load(open('$OUT/conformance.json'))
same=[x for x in c if x['same_gpu']]
print(f\"{len(c)} serial/parallel pairs, {len(same)} on the same GPU: init obs equal {sum(x['initial_observation_equal'] for x in same)}, success equal {sum(x['success_equal'] for x in same)}, action trace equal {sum(x['action_trace_equal'] for x in same)}\")")"
S "exp5 pi05: ALL DONE"
