#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TH_OUT="${TH_OUT:-$workspace/results}"
source "$workspace/exact_runtime.sh"
source "$workspace/exact-project/h100_env.sh"

selection="${1:-all}"
if (( $# > 1 )) || [[ ! "$selection" =~ ^(all|gr00t-robocasa|xiaomi-robocasa)$ ]]; then
    printf 'Usage: %s [all|gr00t-robocasa|xiaomi-robocasa]\n' "$0" >&2
    exit 2
fi

gr_workers="${TH_GR_SUCCESS_WORKERS:-7}"
xr_workers="${TH_XR_SUCCESS_WORKERS:-5}"
for count in "$gr_workers" "$xr_workers"; do
    if [[ ! "$count" =~ ^[1-9][0-9]*$ ]] || ((count > 240)); then
        printf 'Invalid worker count: %s\n' "$count" >&2
        exit 2
    fi
done

exec 9>"$workspace/run.lock"
flock -n 9
mkdir -p "$workspace/logs"
log="$(mktemp -d "$workspace/logs/success-$(date +%Y%m%dT%H%M%S)-XXXXXX")"
printf '%s\n' "$log" > "$workspace/logs/current"
printf 'Success stage logs: %s\n' "$log"
nvidia-smi pmon -s um -o DT > "$log/gpu-process-utilization.log" 2>&1 9>&- &
process_monitor="$!"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv --loop-ms=1000 > "$log/gpu-memory.csv" 2>&1 9>&- &
memory_monitor="$!"
stop_monitors() {
    kill "$process_monitor" "$memory_monitor" 2>/dev/null || true
    wait "$process_monitor" "$memory_monitor" || true
}
trap stop_monitors EXIT

run_worker() {
    local pair="$1" condition="$2" workers="$3" index="$4" worker_log="$5"
    local attempt attempt_log
    for attempt in 1 2 3; do
        attempt_log="$worker_log.attempt-$attempt"
        if "$pair_python" -u "$TH_OUT/success_shard.py" --pair "$pair" --condition "$condition" \
            --out "$TH_OUT" --shards "$workers" --index "$index" > "$attempt_log" 2>&1; then
            return 0
        fi
        if rg -qi 'CUDA out of memory|OutOfMemoryError|EGL_BAD_ALLOC|std::bad_alloc' "$attempt_log"; then
            return 99
        fi
        printf 'Attempt %s failed, see %s\n' "$attempt" "$attempt_log" >&2
    done
    return 1
}

run_pair() {
    local pair="$1" workers="$2"
    shift 2
    local pair_python condition index pid rc status
    local -a pids
    if [[ "$pair" == gr00t-robocasa ]]; then
        pair_python="$TH_GR_PY"
        export PYTHONPATH="$TH_PROJECT/groot/n16/cache/overlay:$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16"
    else
        pair_python="$TH_XR_PY"
        unset PYTHONPATH
    fi
    for condition in "$@"; do
        while true; do
            printf '%s %s %s success with %s workers\n' \
                "$(date --iso-8601=seconds)" "$pair" "$condition" "$workers"
            pids=()
            status=0
            for ((index=0; index<workers; index++)); do
                run_worker "$pair" "$condition" "$workers" "$index" \
                    "$log/$pair.$condition.$workers.$index.log" &
                pids+=("$!")
            done
            for pid in "${pids[@]}"; do
                if wait "$pid"; then continue; else rc="$?"; fi
                if [[ "$rc" = 99 && "$status" != 1 ]]; then status=99; else status=1; fi
            done
            if [[ "$status" = 0 ]]; then break; fi
            if [[ "$status" != 99 || "$workers" = 1 ]]; then
                printf '%s %s failed, see %s\n' "$pair" "$condition" "$log" >&2
                return 1
            fi
            workers=$((workers - 1))
            printf '%s %s allocation failed; retrying pending keys with %s workers\n' \
                "$pair" "$condition" "$workers" >&2
        done
        "$pair_python" -u "$TH_OUT/success_shard.py" --pair "$pair" --condition "$condition" \
            --out "$TH_OUT" --check-only
    done
}

if [[ "$selection" = all || "$selection" = gr00t-robocasa ]]; then
    run_pair gr00t-robocasa "$gr_workers" dense th0.98 th0.96 th0.94
fi
if [[ "$selection" = all || "$selection" = xiaomi-robocasa ]]; then
    run_pair xiaomi-robocasa "$xr_workers" dense th0.96 th0.94 th0.92 th0.90 th0.88
fi
