#!/bin/bash
# Waits until no exp5 chain/pool/probe process is left, then: probe summary -> README -> export -> git commit
# (3FLOOR branch ditpa-baseline-hinton; commit only, never push).
D=${PROJECT_ROOT}/exp5_ditpa
R=${HOME}/git/3FLOOR
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
sleep 120
while pgrep -f "pool\.py --work|run_th_cont\.sh|run_th_post_calib\.sh|conf_post\.sh|scratchpad/rep(12)?\.sh|probe_conf_pi05\.sh" > /dev/null; do sleep 120; done
S "exp5 final export: all chains finished"
/usr/bin/python3 probe_conf_pi05.py > logs/probe_conf_pi05.log 2>&1
/usr/bin/python3 write_readme.py > logs/final_export.log 2>&1 && /usr/bin/python3 export_3floor.py >> logs/final_export.log 2>&1 \
  || { S "exp5 final export FAILED (logs/final_export.log)"; exit 1; }
cd $R
[ "$(git branch --show-current)" = ditpa-baseline-hinton ] || { S "exp5 final export: 3FLOOR not on ditpa-baseline-hinton, not committed"; exit 1; }
git add DiTPA_baseline
git diff --cached --quiet && { S "exp5 final export: nothing new to commit"; exit 0; }
SUM=$(cd $D && /usr/bin/python3 -c "
import csv, pathlib
for p in ('pi-libero','gr00t-libero','gr00t-robocasa','xiaomi-robocasa'):
    f = pathlib.Path('results')/p/'summary.csv'
    if f.exists():
        r = list(csv.DictReader(f.open()))
        print(f'- {p}: ' + ', '.join(f\"{x['condition']} {x['success']}/{x['episodes']}\" for x in r))
    else:
        print(f'- {p}: not finished')")
git commit -q -F - <<EOF
Update Hinton DiTPA S2 baseline with all finished pairs

Closed-loop success (paired with dense on the same GPU):
$SUM

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
S "exp5 final export: committed $(git log --oneline -1) on ditpa-baseline-hinton (not pushed)"
