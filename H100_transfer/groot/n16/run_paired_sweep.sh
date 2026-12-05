#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source environment.sh
mkdir -p logs results
exec 9>results/.sweep.lock
flock -w 45 9 || { echo "A LIBERO sweep already owns this queue"; exit 1; }
exec >>logs/paired_sweep.log 2>&1

phase() {
    echo "$(date --iso-8601=seconds) $*" | tee results/queue_state.tmp
    mv -f results/queue_state.tmp results/queue_state
}
trap 'phase "FAILED exit=$? line=$LINENO"; exit 1' ERR
phase "Waiting for measured model-specific sensitivity maps"
while [[ ! -s results/calibration/maps/M_40.json || ! -s results/calibration/maps/M_60.json ]]; do
    sleep 10
done
"$GROOT_PYTHON" - <<'PY'
import json
from pathlib import Path
for name in ('M_40', 'M_60'):
    cfg = json.loads(Path(f'results/calibration/maps/{name}.json').read_text())
    plan = set(map(tuple,cfg['plan']))
    assert cfg['steps']==10 and plan and len(plan)==len(cfg['plan'])
    assert all(0<k<9 and 0<=l<32 and m in ('attn','mlp') for k,l,m in plan)
    assert all(not ((k+1,l,m) in plan and (k+2,l,m) in plan) for k,l,m in plan)
PY
for config_name in base10 M_40 S6 S4 U_r4 M_60; do
    phase "Evaluating $config_name with paired initial states"
    "$GROOT_PYTHON" -u run_libero.py --configs "$config_name"
    "$GROOT_PYTHON" verify_records.py "$config_name"
done
phase "Completed six full configurations"
