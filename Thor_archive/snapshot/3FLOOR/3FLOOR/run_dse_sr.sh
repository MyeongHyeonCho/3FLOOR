#!/bin/bash
# Stage-6 DSE closed-loop SR check (user request 2026-12-04 ~23:20: "60%, 70% 두 점 돌려줘").
# N7_s600 (7 steps + 43 % reuse, 60.2 % total saving) on GPU1, N7_s700 (7 steps + 58 % reuse, 70.3 %) on GPU0; eager (same hook path
# as the offline DSE and every earlier SR run). Paired with the stage-3 10-step run; the GPU0 run is also paired with base10_gpu0
# (results/ladder_sr, 150/160). GPU gates as in run_2gpu.sh. If the GPU0 run fails, it is finished on GPU1.
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
G1(){ ( use_gpu 1 > /dev/null; export EXP2_GPU=1; python -u "$@" ); }
G0(){ ( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_IGNORE_UTIL=1 EXP2_MEM_CAP_GIB=10; python -u "$@" ); }
S "run_dse_sr.sh: START (N7_s600 on GPU1, N7_s700 on GPU0; 160 episodes each, eager)"
G1 rollout_eval.py configs_dse_sr/N7_s600.json --out results/dse_sr > logs/dse_sr_g1.log 2>&1 & p1=$!
sleep 30
G0 rollout_eval.py configs_dse_sr/N7_s700.json --out results/dse_sr > logs/dse_sr_g0.log 2>&1 & p0=$!
wait $p1 || S "DSE SR GPU1 (N7_s600) FAILED (logs/dse_sr_g1.log)"
if ! wait $p0; then
  S "DSE SR GPU0 (N7_s700) exited non-zero (logs/dse_sr_g0.log): finishing on GPU1 (resumes from its episodes)"
  G1 rollout_eval.py configs_dse_sr/N7_s700.json --out results/dse_sr > logs/dse_sr_g1b.log 2>&1 || S "DSE SR GPU1 fallback FAILED (logs/dse_sr_g1b.log)"
fi
CPU ladder.py srreport > logs/dse_srreport.log 2>&1 || S "DSE SR srreport FAILED (logs/dse_srreport.log)"
CPU summary.py > /dev/null 2>&1
S "run_dse_sr.sh: DONE"
