#!/bin/bash
D=/home/tykim/pi05_attn_reuse_project/exp2_module_reuse
cd $D
P=$(pgrep -f "python -u stage9.py greedy" | head -1)
[ -z "$P" ] && exit 0
m=$(stat -c %Y results/stage9/greedy_state.json)
while kill -0 $P 2>/dev/null && [ "$(stat -c %Y results/stage9/greedy_state.json)" = "$m" ]; do sleep 1; done
kill $P 2>/dev/null
echo "[$(date '+%m-%d %H:%M:%S')] stage9 greedy stopped right after round $(python3 -c "import json;print(len(json.load(open('results/stage9/greedy_state.json'))['log']))") to apply the memory-only gate; run_stage9b.sh resumes it on GPU1 in 60 s" >> STATUS
