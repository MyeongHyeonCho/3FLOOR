#!/bin/bash
# check B on GPU1 (first attempt OOM at 05:52): retry under the GPU admission lock until it runs
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
cd $D; PY=$(which python); W=$D/work/pi05; M=$D/maps/pi-libero; OUT=$D/results/pi-libero
for i in $(seq 1 200); do
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 EXP5_GPU=1 EXP2_MEM_CAP_GIB=12
    $PY -u check_b_pi05.py --calib $W/calib --maps $M --out $OUT/check_b_g1.json > logs/check_b_pi05_g1.log 2>&1 )
  rc=$?
  if [ $rc -eq 0 ]; then
    S "exp5 pi05 B (GPU1, same-GPU calls): $(python3 -c "import json;d=json.load(open('$OUT/check_b_g1.json'));print('all bit-exact' if d['all_bit_exact'] else 'NOT bit-exact', len(d['calls']), 'calls of', d['episodes'])")"
    exit 0
  fi
  grep -q "out of memory\|OutOfMemoryError" logs/check_b_pi05_g1.log || { S "exp5 pi05 B (GPU1): FAILED rc=$rc (logs/check_b_pi05_g1.log)"; exit 1; }
  sleep 180
done
