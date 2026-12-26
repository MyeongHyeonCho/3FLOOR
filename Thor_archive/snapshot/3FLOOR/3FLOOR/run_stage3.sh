#!/bin/bash
# Stage 3 chain: waits for the stage-2 process (PID $1), selects configs (G2 rule), checks compile of the fixed-map
# wrapper on GPU1 (gated), tries Q1 timing (only if GPU1 has no other process), then closed-loop SR per config.
# Fixed-map / step configs run compiled (max-autotune) if the compile check passes, else eager; online-delta configs
# are eager (dynamic), with an eager 10-step baseline for their pairing. Every python step gates on GPU1 (gpu_gate).
W=${1:-}
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
if [ -n "$W" ]; then S "run_stage3.sh: waiting for stage-2 pid $W"; while kill -0 "$W" 2>/dev/null; do sleep 60; done; fi
cd $D
grep -q "STAGE2 DONE" STATUS || { S "run_stage3.sh: stage 2 not done -> stop"; exit 1; }
source /home/tykim/shchoi_env_261129/env_pi05.sh > /dev/null 2>&1; use_gpu 1 > /dev/null
cd $D
python summary.py > /dev/null 2>&1
python select_stage3.py > logs/stage3_select.log 2>&1 || { S "stage3 select FAILED (logs/stage3_select.log)"; exit 1; }
S "stage3: configs selected ($(python -c "import json;s=json.load(open('configs_stage3/selection.json'));print(s['rule'],'|',' '.join(c['name'] for c in s['configs']))"))"
MAP=$(python -c "import json;s=json.load(open('configs_stage3/selection.json'));c=[c['name'] for c in s['configs'] if not c['online'] and c['name'] not in ('base10','S6','S4')];print(f'thor/maps/{c[0]}.json' if c else '')")
python -u thor/check_wrapper.py --compile ${MAP:+--map $MAP} > logs/compile_check.log 2>&1 || S "compile check script FAILED (logs/compile_check.log)"
OK=$(python -c "import json;print(int(json.load(open('results/thor_wrapper_check.json')).get('compile',{}).get('ok',False)))" 2>/dev/null || echo 0)
python -u q1_timing.py > logs/q1_timing.log 2>&1 || S "Q1 timing FAILED (logs/q1_timing.log)"
CF=$(python -c "import json;s=json.load(open('configs_stage3/selection.json'));print(' '.join(c['file'] for c in s['configs'] if not c['online']))")
OL=$(python -c "import json;s=json.load(open('configs_stage3/selection.json'));print(' '.join(c['file'] for c in s['configs'] if c['online']))")
if [ "$OK" = "1" ]; then
  S "stage3: compile check OK -> fixed-map/step configs with torch.compile max-autotune"
  python -u rollout_eval.py --compile max-autotune $CF > logs/stage3_compile.log 2>&1 || {
    S "stage3 compiled run FAILED (logs/stage3_compile.log) -> eager for the same configs"
    python -u rollout_eval.py $CF > logs/stage3_eager_fallback.log 2>&1 || S "stage3 eager fallback FAILED"; }
  if [ -n "$OL" ]; then
    S "stage3: online-delta configs eager (+ eager 10-step for pairing)"
    python -u rollout_eval.py configs_stage3/base10.json $OL > logs/stage3_eager.log 2>&1 || S "stage3 eager run FAILED"
  fi
else
  S "stage3: compile check not OK -> all configs eager (see results/thor_wrapper_check.json)"
  python -u rollout_eval.py $CF $OL > logs/stage3_eager.log 2>&1 || S "stage3 eager run FAILED (logs/stage3_eager.log)"
fi
grep -q '"measured": true' results/q1_timing.json 2>/dev/null || python -u q1_timing.py > logs/q1_timing_retry.log 2>&1
python summary.py > /dev/null 2>&1
S "run_stage3.sh: STAGE3 DONE"
