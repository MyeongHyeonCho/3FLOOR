#!/bin/bash
# Serial conformance set on one GPU, retried until the worker passes GPU admission and finishes all units.
#   retry_conf.sh PAIR GPU NEED_GIB
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D; PAIR=$1; g=$2; NEED=$3
if [ $PAIR = pi-libero ]; then W=$D/work/pi05; else W=$D/work/$PAIR; fi
M=$D/maps/$PAIR; C=$W/conf_g$g
n=$(ls $C/units | wc -l)
for i in $(seq 1 400); do
  [ $(ls $C/done 2>/dev/null | wc -l) -ge $n ] && break
  rm -f $C/claims/*
  ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1) \
      EXP5_GPU=$g EXP5_NEED_GIB=$NEED EXP5_MEM_CAP_GIB=$((NEED+2)) EXP2_MEM_CAP_GIB=$((NEED+2))
    if [ $PAIR = pi-libero ]; then
      source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D
      export CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1)
      python -u pi05_worker.py --work $C --maps $M
    else
      $D/run_th_worker.sh $PAIR $C --maps $M
    fi ) > logs/conf_${PAIR}_g${g}_retry.log 2>&1
  [ $(ls $C/done 2>/dev/null | wc -l) -ge $n ] && break
  grep -q "out of memory" logs/conf_${PAIR}_g${g}_retry.log || { S "exp5 $PAIR conformance GPU$g: worker failed (logs/conf_${PAIR}_g${g}_retry.log)"; exit 1; }
  sleep 180
done
S "exp5 $PAIR conformance serial GPU$g: $(ls $C/done | wc -l)/$n episodes done (retry_conf.sh)"
