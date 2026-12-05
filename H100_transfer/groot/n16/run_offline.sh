#!/usr/bin/env bash
# GPU-sharing slot becomes available once the six-arm Kitchen job releases its policy.
set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
exec 9>results/calibration/.libero-offline.lock
flock -n 9 || { echo "Another LIBERO offline worker holds the calibration lock"; exit 1; }
while ! grep -q 'Completed six full configurations' results/queue_state; do
    if grep -q ' complete$' ../../groot16-robocasa/results/queue_state; then
        if python3 -c 'import json,sys; from pathlib import Path; root=Path("../../groot16-robocasa/results"); runs=[json.loads(x) for x in (root/"episodes.jsonl").read_text().splitlines()]; replay=json.loads((root/"heldout.json").read_text()); keys=lambda a:{(r["task"],r["condition"]) for r in a}; sys.exit(not(len(keys(runs))==144 and keys(runs)==keys(replay)))'; then
            echo "$(date --iso-8601=seconds) Kitchen-24 paired and held-out data complete, starting LIBERO offline."
            break
        fi
    fi
    sleep 10
done
run_offline() {
    for suite in libero_spatial libero_10; do
        "$GROOT_PYTHON" -u calibrate.py offline --partition test --suite "$suite"
    done
    "$GROOT_PYTHON" -u calibrate.py summary --partition test
}
run_offline
for suite in libero_spatial libero_10; do
    "$GROOT_PYTHON" -u calibrate.py sensitivity --suite "$suite" --steps 4
done
"$GROOT_PYTHON" -u calibrate.py maps --steps 4
run_offline
