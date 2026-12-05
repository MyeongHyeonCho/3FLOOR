#!/usr/bin/env bash
# Run the primary ten-step source-matched calibration before the paired rollout sweep.
set -eo pipefail
cd "$(dirname "$0")"
source environment.sh
while [ "$(find observations -name complete.json | wc -l)" -lt 35 ]; do sleep 5; done
while pgrep -u "$(id -u)" -f '[r]un_libero\.py .*--phase calibration([[:space:]]|$)' > /dev/null; do sleep 2; done
"$GROOT_PYTHON" -u calibrate.py split
for suite in libero_spatial libero_10; do
  "$GROOT_PYTHON" -u calibrate.py sensitivity --suite "$suite" --steps 10
done
"$GROOT_PYTHON" -u calibrate.py maps --steps 10
