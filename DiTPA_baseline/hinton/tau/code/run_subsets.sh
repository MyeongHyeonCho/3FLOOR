#!/bin/bash
# exp5 state-aware profile (user request 12-06): every whole-step reuse subset, measured in the state it produces.
#  - pi0.5: offline on the saved exp2 observations (train 140 + test 140), one process; waits for 15.5 GB free on a GPU
#    (GPU0 preferred), allocator cap 14 GiB.
#  - GR00T-LIBERO then GR00T-RoboCasa: the DiTPA calibration episodes again (dense), pool on both GPUs, at most 2
#    workers per GPU so that the running Xiaomi sweep keeps its share. Xiaomi is not part of this run.
# Outputs: results/pi-libero/subsets/, work/<pair>/subsets/out (analysis: fit_subsets.py).
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th

pi(){
  ( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D; PY=$(which python)
    S "exp5 subsets pi05: waiting for 15.5 GB free on a GPU"
    while true; do
      for g in 0 1; do
        f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
        [ "$f" -ge 15500 ] && break 2
      done
      sleep 30
    done
    S "exp5 subsets pi05: start on GPU$g (512 subsets x 280 calls, offline)"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g EXP2_MEM_CAP_GIB=14
    $PY -u subset_pi05.py --out $D/results/pi-libero/subsets/subsets_pi05.npz > logs/subsets_pi05.log 2>&1 \
      && S "exp5 subsets pi05: DONE GPU$g $(grep -o '"wall_s": [0-9.]*' results/pi-libero/subsets/subsets_pi05.json)" \
      || S "exp5 subsets pi05: FAILED (logs/subsets_pi05.log)" ); }

th(){ # PAIR
  local P=$1 W=$D/work/$1/subsets
  S "exp5 subsets $P: pool start ($(ls $W/units | wc -l) dense episodes, every reuse subset per call)"
  $PY3 -u pool.py --work $W --name ${P}_subsets --need-gib 10 --max-per-gpu 2 --stagger 60 -- \
      $D/run_th_subsets_worker.sh $P $W > logs/pool_${P}_subsets.log 2>&1 \
    && S "exp5 subsets $P: DONE ($(ls $W/out | wc -l) episodes)" || S "exp5 subsets $P: pool FAILED"; }

S "exp5 subsets: start (pi05 offline + gr00t-libero -> gr00t-robocasa)"
pi & P1=$!
th gr00t-libero
th gr00t-robocasa
wait $P1
S "exp5 subsets: all finished"
