#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
rc_dir=$PWD
while [[ ! -e ../primary-workloads.done ]]; do sleep 10; done
exec 9>../timing.lock
flock -x 9
source ../groot/n16/environment.sh
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do sleep 10; done
while true; do
  if "$GROOT_PYTHON" -u "$rc_dir/measure.py"; then break; else rc=$?; fi
  if [[ "$rc" != "75" ]]; then exit "$rc"; fi
  sleep 15
done
