#!/bin/bash
# exp5 pi0.5-LIBERO chain (DiTPA S2 baseline, plan "10단계(수정본)"): waits for the calibration pool, then
#   A fit -> maps/pi-libero/ditpa_d40.json, ditpa_d20.json + THOR_SCHEDULE_READY
#   B check (bit-exact + executed ops) | conformance (serial, one worker per GPU)
#   C eval pool (dense, ditpa_d40, ditpa_d20; 130 episodes, episode-major, both GPUs) -> report
#   D offline (test observations)
# Resumable: every phase skips finished work.   setsid nohup bash run_pi05.sh > logs/run_pi05.log 2>&1 &
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
cd $D
PY=$(which python)
W=$D/work/pi05
M=$D/maps/pi-libero
OUT=$D/results/pi-libero
CPU(){ CUDA_VISIBLE_DEVICES="" PYTHONPATH=$D/../exp2_module_reuse $PY "$@"; }
G(){ # G gpu cmd...  (one process on a fixed GPU, memory cap 14 GiB)
  local g=$1; shift
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1) \
      EXP5_GPU=$g EXP2_MEM_CAP_GIB=14; "$@" ); }
freest(){ nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1; }
wait_mem(){ # wait until GPU $1 has >= $2 MiB free
  while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $2 ]; do sleep 30; done; }

# ---- A: wait for calibration, fit
until grep -q "pool pi05_calib: \(DONE\|ABORT\)" $W/calib/POOL.log 2>/dev/null; do sleep 30; done
grep -q "pool pi05_calib: ABORT" $W/calib/POOL.log && { S "exp5 pi05 A: calibration pool ABORTED (see $W/calib/logs)"; exit 1; }
mkdir -p $M $OUT
CPU fit_ditpa.py --pair pi-libero --steps 10 --layers 18 --calib $W/calib/out --maps $M --n 4 2 \
    --saved-fraction x2core:saved_fraction > logs/fit_pi05.log 2>&1 || { S "exp5 pi05 A: fit FAILED (logs/fit_pi05.log)"; exit 1; }
SUM=$(CPU -c "
import json; d=json.load(open('$M/ditpa_fit_pi-libero.json'))
print('; '.join(f\"{k}: steps {v['chosen_steps']} (candidates {v['candidates']}, tau {v['tau']:.5f}), {v['reused_cells']} cells, saved {100*v['saved_fraction_nominal']:.1f}% nominal\" for k,v in d['maps'].items()))")
S "THOR_SCHEDULE_READY pi-libero: $M/ditpa_d40.json, $M/ditpa_d20.json -- $SUM"
printf '\n## pi-libero schedule (%s)\nTHOR_SCHEDULE_READY: `%s/ditpa_d40.json` (main), `%s/ditpa_d20.json`\n%s\n' "$(date '+%m-%d %H:%M')" "$M" "$M" "$SUM" >> SUMMARY.md

# ---- B check + conformance (serial: one worker per GPU), in parallel
g=$(freest)
( [ -f $OUT/check_b.json ] || G $g $PY -u check_b_pi05.py --calib $W/calib --maps $M --out $OUT/check_b.json > logs/check_b_pi05.log 2>&1 \
    && S "exp5 pi05 B: $(CPU -c "import json;d=json.load(open('$OUT/check_b.json'));print('all bit-exact' if d['all_bit_exact'] else 'NOT bit-exact', '| skipped steps run:', d['ops']['modules_in_skipped_steps'])")" \
    || S "exp5 pi05 B: check FAILED (logs/check_b_pi05.log)" ) &
pB=$!
for g in 0 1; do
  $PY make_units.py conf $W/conf_g$g dense ditpa_d40 > /dev/null
  wait_mem $g 16000
  G $g $PY -u pi05_worker.py --work $W/conf_g$g --maps $M > logs/conf_pi05_g$g.log 2>&1 &
  sleep 60
done
wait
S "exp5 pi05 conformance serial runs done ($(ls $W/conf_g0/done | wc -l)+$(ls $W/conf_g1/done | wc -l) of 8 episodes x 2 conditions)"

# ---- C eval pool
$PY make_units.py eval $W/eval dense ditpa_d40 ditpa_d20 > /dev/null
S "exp5 pi05 C: eval pool start (130 episodes x dense/ditpa_d40/ditpa_d20, both GPUs)"
$PY -u pool.py --work $W/eval --name pi05_eval --need-gib 12 --max-per-gpu 5 --stagger 45 -- \
    $PY -u $D/pi05_worker.py --work $W/eval --maps $M > logs/pool_pi05_eval.log 2>&1 \
  || { S "exp5 pi05 C: eval pool FAILED (logs/pool_pi05_eval.log)"; exit 1; }
CPU report.py --pair pi-libero --eval $W/eval --out $OUT --conds dense ditpa_d40 ditpa_d20 --conf $W/conf_g0 $W/conf_g1 \
    > logs/report_pi05.log 2>&1 || S "exp5 pi05 C: report FAILED (logs/report_pi05.log)"
S "exp5 pi05 C: DONE $(CPU -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'})\" for x in r))")"

# ---- D offline
g=$(freest)
G $g $PY -u offline_d_pi05.py --maps $M --out $OUT/offline_d.json > logs/offline_d_pi05.log 2>&1 \
  && S "exp5 pi05 D: $(CPU -c "
import json; d=json.load(open('$OUT/offline_d.json')); c=d['conditions']
print(' | '.join(f\"{k} med {v['median']:.2e} mean {v['mean']:.2e} p90 {v['p90']:.2e}\" for k,v in c.items()), '| D40 win', d.get('ditpa_d40_win_rate'))")" \
  || S "exp5 pi05 D: FAILED (logs/offline_d_pi05.log)"
wait $pB
S "exp5 pi05: ALL DONE"
