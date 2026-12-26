#!/bin/bash
# Stage-6 DSE remainder + stage 7 (A, B, C) on two GPUs. Replaces run_dse.sh / run_ladder.sh (stopped 2026-12-04 ~21:45).
# User decisions 2026-12-04 evening: GPU1 gate = util <= 10 % and free >= 10 GB (incl. own memory); GPU0 may be used for
# accuracy / SR work even while sbkim's jobs keep it busy ("좀 느려져도 돼"; latency is measured on Thor): memory-only gate
# (free >= 10 GB) and a 10 GiB torch allocator cap so our job cannot push their processes out of memory.
# Offline phases: one worker per GPU on the same unit list (atomic claim files), then a GPU1 pass for units a failed
# worker left. Every offline comparison is inside one unit (same GPU); unit files record their GPU.
# SR (C): configs split over the two GPUs; when GPU0 runs a config it also re-runs the 10-step baseline (GPU check).
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
summ(){ CPU summary.py > /dev/null 2>&1; }
G1(){ ( use_gpu 1 > /dev/null; export EXP2_GPU=1; python -u "$@" ); }
G0(){ ( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_IGNORE_UTIL=1 EXP2_MEM_CAP_GIB=10; python -u "$@" ); }
both(){  # both NAME script args...   -> 0 if every unit is done
  local n=$1; shift
  G1 "$@" > logs/${n}_g1.log 2>&1 & local p1=$!
  sleep 30
  G0 "$@" > logs/${n}_g0.log 2>&1 & local p0=$!
  wait $p1; local r1=$?; wait $p0; local r0=$?
  [ $r1 -ne 0 ] && S "$n: GPU1 worker exited $r1 (logs/${n}_g1.log)"
  [ $r0 -ne 0 ] && S "$n: GPU0 worker exited $r0 (logs/${n}_g0.log); GPU1 takes its units"
  G1 "$@" > logs/${n}_sweep.log 2>&1   # fills anything left (a dead worker's claim is taken over)
}
S "run_2gpu.sh: START (stage6 DSE eval remainder -> report -> stage7 sens -> A -> B -> C; GPU1 + GPU0)"

both dse_eval dse.py eval || { S "stage6 DSE eval FAILED (logs/dse_eval_*.log)"; exit 1; }
CPU dse.py report > logs/dse_report.log 2>&1 || S "stage6 DSE report FAILED (logs/dse_report.log)"
summ; S "stage6 DSE: DONE (results/dse/report.json, figs/dse.png; SUMMARY.md updated)"

both ladder_sens ladder.py sens || { S "stage7 sens FAILED (logs/ladder_sens_*.log)"; exit 1; }
both ladder_A ladder.py offline A || { S "stage7 A offline FAILED (logs/ladder_A_*.log)"; exit 1; }
CPU ladder.py report A > logs/ladder_reportA.log 2>&1 || { S "stage7 A report FAILED (logs/ladder_reportA.log)"; exit 1; }
CPU ladder.py thor > logs/ladder_thor.log 2>&1 || S "stage7 D thor maps FAILED (logs/ladder_thor.log)"
summ; S "stage7 A: DONE (results/ladder/report_A.json, figs/ladder_A.png; SUMMARY.md updated)"
both ladder_B ladder.py offline B || { S "stage7 B offline FAILED (logs/ladder_B_*.log)"; exit 1; }
CPU ladder.py report B > logs/ladder_reportB.log 2>&1 || { S "stage7 B report FAILED (logs/ladder_reportB.log)"; exit 1; }
summ; S "stage7 B: DONE (results/ladder/report_B.json, figs/ladder_B.png; SUMMARY.md updated)"

CFGS=($(CPU ladder.py srconfigs 2> logs/ladder_srconfigs.log | tail -1))
[ -f configs_ladder/selection.json ] || { S "stage7 C srconfigs FAILED (logs/ladder_srconfigs.log)"; exit 1; }
S "stage7 C: SR set $(CPU -c "import json;d=json.load(open('configs_ladder/selection.json'));print(d['order'], 'same outputs as existing runs:', d['same_as'], 'to run:', d['run'])")"
n=${#CFGS[@]}
if [ $n -ge 2 ]; then
  echo '{"name": "base10_gpu0", "family": "S", "steps": 10, "why": "10-step baseline re-run on GPU0 (GPU check for stage-7 SR runs on GPU0)"}' > configs_ladder/base10_gpu0.json
  R1=("${CFGS[@]:0:n-1}"); R0=("${CFGS[@]:n-1:1}")
  S "stage7 C: GPU1 runs ${R1[*]##*/}; GPU0 runs ${R0[*]##*/} + base10_gpu0 (GPU check)"
  G1 rollout_eval.py "${R1[@]}" --out results/ladder_sr > logs/ladder_sr_g1.log 2>&1 & p1=$!
  sleep 30
  G0 rollout_eval.py "${R0[@]}" configs_ladder/base10_gpu0.json --out results/ladder_sr > logs/ladder_sr_g0.log 2>&1 & p0=$!
  wait $p1 || S "stage7 C SR GPU1 FAILED (logs/ladder_sr_g1.log)"
  if ! wait $p0; then
    S "stage7 C SR GPU0 exited non-zero (logs/ladder_sr_g0.log): finishing ${R0[*]##*/} on GPU1 (resumes from its episodes; GPU check dropped)"
    G1 rollout_eval.py "${R0[@]}" --out results/ladder_sr > logs/ladder_sr_g1b.log 2>&1 || S "stage7 C SR GPU1 fallback FAILED (logs/ladder_sr_g1b.log)"
  fi
elif [ $n -eq 1 ]; then
  G1 rollout_eval.py "${CFGS[@]}" --out results/ladder_sr > logs/ladder_sr_g1.log 2>&1 || S "stage7 C SR FAILED (logs/ladder_sr_g1.log)"
fi
CPU ladder.py srreport > logs/ladder_srreport.log 2>&1 || S "stage7 C srreport FAILED (logs/ladder_srreport.log)"
summ; S "run_2gpu.sh: DONE"
