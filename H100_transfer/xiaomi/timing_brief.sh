#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
exec 9>../timing.lock
flock -x 9
while nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -qE '[0-9]'; do sleep 2; done
xr_server measure_brief.py > logs/latency_brief.log 2>&1
