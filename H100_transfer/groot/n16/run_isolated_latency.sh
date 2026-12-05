#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source environment.sh
base=$(cd ../.. && pwd)
while [[ ! -f "$base/primary-workloads.done" ]]; do sleep 15; done
while true; do
    if "$GROOT_PYTHON" measure_latency.py --check-idle >/dev/null; then
        set +e
        flock "$base/timing.lock" "$GROOT_PYTHON" -u measure_latency.py
        result=$?
        set -e
        if [[ "$result" -eq 0 ]]; then exit 0; fi
        if [[ "$result" -ne 75 ]]; then exit "$result"; fi
    fi
    sleep 15
done
