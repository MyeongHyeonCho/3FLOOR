#!/bin/bash
# Stage 9 revised plan (user 12-05 17:20) + GPU policy (17:25): both GPUs only when idle (util <= 10 %, free incl. own
# >= 10 GB - relaxed from 16 GB at the user's request); no GPU0 hand-over of the greedy.
#  1. stop the old greedy process right after its next per-round state write (nothing lost)
#  2. GPU1: A. GPU check outputs on the snapshot; then resume the greedy on GPU1 (waits at the gate if GPU1 is busy)
#  3. GPU0 (background): waits for GPU0 to be idle -> A. compare -> B-2: independent jobs (M-BU n selection + test, I2
#     re-run, extreme-call seeds); B-1: stops (split greedy to be enabled)
#  4. after the greedy (incl. its test eval on GPU1): report, then GPU1 takes whatever job is left; final report
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1
cd $D
CPU(){ CUDA_VISIBLE_DEVICES="" python "$@"; }
G1(){ ( use_gpu 1 > /dev/null; export EXP2_GPU=1 EXP2_MEM_MIN_MB=10000; python -u "$@" ); }
G0(){ ( use_gpu 0 > /dev/null; export EXP2_GPU=0 EXP2_MEM_MIN_MB=10000 EXP2_MEM_CAP_GIB=10; python -u "$@" ); }
ST=results/stage9/greedy_state.json
S "run_stage9b.sh: START (revised stage 9; GPU gate util <= 10 % and free >= 10 GB on both GPUs)"
OLD=1859772
if kill -0 $OLD 2>/dev/null; then
  m=$(stat -c %Y $ST)
  while kill -0 $OLD 2>/dev/null && [ "$(stat -c %Y $ST)" = "$m" ]; do sleep 1; done
  kill $OLD 2>/dev/null; while kill -0 $OLD 2>/dev/null; do sleep 1; done
  S "stage9: old greedy process stopped right after round $(python3 -c "import json;print(len(json.load(open('$ST'))['log']))") (state saved) -> GPU check, then resume on GPU1"
fi
G1 stage9b.py gpucheck > logs/s9b_gpucheck_g1.log 2>&1 || S "stage9b GPU1 check FAILED (logs/s9b_gpucheck_g1.log)"
G0 stage9b.py worker > logs/s9b_worker_g0.log 2>&1 &
p0=$!
for i in 1 2 3 4 5 6; do
  G1 stage9.py greedy > logs/s9greedy_g1b.log 2>&1 && break
  S "stage9 greedy: GPU1 exit $? (attempt $i, logs/s9greedy_g1b.log) -> retry on GPU1 in 60 s"; sleep 60
done
CPU stage9b.py report > logs/s9b_report.log 2>&1; CPU summary.py > /dev/null 2>&1
S "stage9 greedy + its test eval: DONE (results/stage9/report.md)"
G1 stage9b.py worker > logs/s9b_worker_g1.log 2>&1 || S "stage9b GPU1 worker FAILED (logs/s9b_worker_g1.log)"
wait $p0; r0=$?
[ $r0 -ne 0 ] && S "stage9b GPU0 worker exit $r0 (logs/s9b_worker_g0.log)"
CPU stage9b.py report > logs/s9b_report.log 2>&1 || S "stage9b report FAILED (logs/s9b_report.log)"
CPU summary.py > /dev/null 2>&1
S "run_stage9b.sh: DONE"
