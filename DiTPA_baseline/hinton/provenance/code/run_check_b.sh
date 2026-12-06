#!/bin/bash
# check B for pi-libero on each GPU, same-GPU calibration episodes only
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1
cd $D; PY=$(which python); W=$D/work/pi05; M=$D/maps/pi-libero; OUT=$D/results/pi-libero
wait_mem(){ while [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $2 ]; do sleep 30; done; }
for g in 0 1; do
  wait_mem $g 12500
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g EXP2_MEM_CAP_GIB=12
    $PY -u check_b_pi05.py --calib $W/calib --maps $M --out $OUT/check_b_g$g.json > logs/check_b_pi05_g$g.log 2>&1 ) \
  && S "exp5 pi05 B (GPU$g, same-GPU calls): $(python3 -c "import json;d=json.load(open('$OUT/check_b_g$g.json'));print('all bit-exact' if d['all_bit_exact'] else 'NOT bit-exact', len(d['calls']), 'calls of', d['episodes'])")" \
  || S "exp5 pi05 B (GPU$g): FAILED (logs/check_b_pi05_g$g.log)"
done
