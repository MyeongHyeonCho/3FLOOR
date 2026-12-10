#!/bin/bash
# Per-milestone publishing for the exp5 sweep (user request 12-06: push to git at every milestone).
# Watches STATUS; on a milestone: sweep_summary -> README -> export -> commit -> push 3FLOOR ditpa-baseline-hinton to origin
# (the fork tykim11/3FLOOR). Milestones: gr00t-robocasa sweep DONE; pi0.5 sweep D line (after its DONE and B).
# The xiaomi DONE line is skipped because run_sweep.sh's own final export/commit follows; that commit is pushed here.
D=${PROJECT_ROOT}/exp5_ditpa
R=${HOME}/git/3FLOOR
PY3=/usr/bin/python3
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
push(){
  cd $R
  [ "$(git branch --show-current)" = ditpa-baseline-hinton ] || { S "exp5 milestone: 3FLOOR not on ditpa-baseline-hinton, not pushed"; return 1; }
  git push origin ditpa-baseline-hinton > $D/logs/milestone_push.log 2>&1 \
    && S "exp5 milestone: pushed $(git log --oneline -1 | cut -c1-90) to origin/ditpa-baseline-hinton" \
    || S "exp5 milestone: push FAILED (logs/milestone_push.log)"; }
export_commit(){ # $1 pair, $2 title
  cd $D
  $PY3 sweep_summary.py > logs/milestone_summary.log 2>&1
  $PY3 write_readme.py > logs/milestone_export.log 2>&1 && $PY3 export_3floor.py >> logs/milestone_export.log 2>&1 \
    || { S "exp5 milestone: export FAILED (logs/milestone_export.log)"; return 1; }
  local body
  body=$($PY3 -c "
import csv, pathlib
f = pathlib.Path('results/$1/sweep/summary.csv')
r = list(csv.DictReader(f.open()))
print(', '.join(f\"{x['condition']} {x['success']}/{x['episodes']}\" + ('' if x['condition'] == 'dense' else f\" (+{x['gained']}/-{x['lost']}, p={float(x['mcnemar_exact_p']):.3f})\") for x in r))")
  cd $R
  git add DiTPA_baseline
  git diff --cached --quiet && { S "exp5 milestone ($1): nothing new to commit"; return 0; }
  git commit -q -F - <<EOF
$2

Sweep (fresh dense + new schedules per episode, same process and GPU):
$body

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
EOF
  push; }
n0=$(wc -l < $D/STATUS)
done_gr=0; done_pi=0
while true; do
  new=$(tail -n +$((n0+1)) $D/STATUS)
  if [ $done_gr = 0 ] && grep -q "exp5 sweep gr00t-robocasa: DONE" <<< "$new"; then
    done_gr=1; export_commit gr00t-robocasa "Add Hinton DiTPA sweep result for GR00T-RoboCasa"
  fi
  if [ $done_pi = 0 ] && grep -qE "exp5 sweep pi05 D:|exp5 sweep pi05 D: FAILED" <<< "$new"; then
    done_pi=1; export_commit pi-libero "Add Hinton DiTPA sweep result for pi0.5-LIBERO (success, check B, offline error)"
  fi
  if grep -q "exp5 sweep export: committed" <<< "$new"; then push; exit 0; fi
  if grep -qE "exp5 sweep export FAILED|exp5 sweep export: nothing new|exp5 sweep export: 3FLOOR not on" <<< "$new"; then
    S "exp5 milestone: final export did not commit, watcher stopped"; exit 1; fi
  sleep 60
done
