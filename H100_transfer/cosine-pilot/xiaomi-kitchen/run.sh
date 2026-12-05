#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../xiaomi/env.sh
export PYTHONHASHSEED=0
socket_dir=$(mktemp -d)
socket="$socket_dir/model"
xr_server run_pilot.py serve "$socket" > server.log 2>&1 &
model_pid=$!
trap 'kill "$model_pid" 2>/dev/null || true; rm -f "$socket"; rmdir "$socket_dir"' EXIT
xr_sim run_pilot.py simulate "$socket" > simulator.log 2>&1 &
sim_pid=$!
# Fail immediately if either side fails during startup.
wait -n "$model_pid" "$sim_pid"
wait "$model_pid" "$sim_pid"
