#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
root=$(dirname "$XR_ROOT")
while ! test -f "$root/primary-workloads.done"; do sleep 5; done
exec 9>"$root/timing.lock"
flock -x 9
test ! -f results/latency.json || exit 0
# Check exclusive use while holding the shared timing lock.
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -qE '[0-9]'; do sleep 5; done
xr_server measure.py > logs/latency.log 2>&1
