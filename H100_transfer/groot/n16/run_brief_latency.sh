#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source environment.sh
lab_root=$(cd ../.. && pwd)
while true; do
    set +e
    flock "$lab_root/timing.lock" "$GROOT_PYTHON" -u measure_latency_brief.py
    status=$?
    set -e
    if [[ "$status" != 75 ]]; then exit "$status"; fi
    sleep 5
done
