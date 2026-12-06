#!/bin/bash
# π0.5 conformance probe 2: libero_10 t9 i5 (dense + ditpa_d40) three more times serially on GPU0, with per-call
# env-observation / action hashes (pi05_worker call_obs_sha16 / call_action_sha16) to see whether runs first diverge
# in a rendered observation (simulator/renderer) or in an action for an identical observation (model).
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
for r in a b c; do
  W=$D/work/pi05/conf_g0_rep_$r
  [ -e $W/done/libero_10_t09_i05 ] && continue
  rm -rf $W
  /usr/bin/python3 -c "
import sys; sys.path.insert(0,'$D'); import claims, pathlib
claims.write_units(pathlib.Path('$W'), {'libero_10_t09_i05': {'kind':'eval','suite':'libero_10','task':9,'init':5,'conditions':['dense','ditpa_d40']}})"
  for i in $(seq 1 1000); do
    margin=$(/usr/bin/python3 -c "import sys; sys.path.insert(0,'$D'); import claims; print(6 if claims.other_users_on_gpu(0) else 2)")
    while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $(( (10+margin)*1024 + 512 )) ]; do sleep 15; done
    rm -f $W/claims/*
    ( source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D
      export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=1 EXP5_GPU=0 EXP2_MEM_CAP_GIB=14 EXP5_NEED_GIB=10
      python -u pi05_worker.py --work $W --maps $D/maps/pi-libero ) > logs/conf_pi05_g0_rep_$r.log 2>&1
    [ -e $W/done/libero_10_t09_i05 ] && break
    grep -q "out of memory" logs/conf_pi05_g0_rep_$r.log || { S "exp5 pi05 probe rep_$r: worker failed"; break; }
    sleep 30
  done
done
/usr/bin/python3 probe_conf_pi05.py > logs/probe_conf_pi05.log 2>&1
S "exp5 pi05 conformance probe: $(/usr/bin/python3 -c "import json; print(json.load(open('$D/results/pi-libero/conformance_probe.json'))['summary'][:400])")"
