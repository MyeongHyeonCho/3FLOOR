#!/usr/bin/env bash
set -euo pipefail

work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="$(dirname "$work")"
export TH_OUT="$work/results"
source "$workspace/exact_runtime.sh"
source "$workspace/exact-project/h100_env.sh"

logs="$work/logs"
mkdir -p "$logs"
if (( $# )); then
    printf 'Usage: %s\n' "$0" >&2
    exit 2
fi

declare -A worker_limit=(
    [gr00t-robocasa]="${TH_GR_SUCCESS_WORKERS:-7}"
    [xiaomi-robocasa]="${TH_XR_SUCCESS_WORKERS:-5}"
)
for count in "${worker_limit[@]}"; do
    if [[ ! "$count" =~ ^[1-9][0-9]*$ ]] || (( count > 240 )); then
        printf 'Invalid worker count: %s\n' "$count" >&2
        exit 2
    fi
done

mapfile -t schedule < <(python3 "$work/observe_additional.py" --schedule)
test "${#schedule[@]}" -eq 8
test -s "$TH_OUT/runner.py"
test -s "$TH_OUT/success_shard.py"
test -s "$TH_OUT/plan.json"

exec 9>"$workspace/run.lock"
if ! flock -w 30 9; then
    printf 'H100 run lock is held by another experiment\n' >&2
    exit 1
fi
printf '%s\n' "$$" > "$logs/launcher.pid"
log="$(mktemp -d "$logs/success-$(date +%Y%m%dT%H%M%S)-XXXXXX")"
printf '%s\n' "$log" > "$logs/current"
printf 'Additional success stage logs: %s\n' "$log"

state() {
    local next="$1"
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$next" > "$logs/status.tmp"
    mv "$logs/status.tmp" "$logs/status"
    cat "$logs/status"
}

nvidia-smi pmon -s um -o DT > "$log/gpu-process-utilization.log" 2>&1 9>&- &
process_monitor="$!"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv --loop-ms=1000 \
    > "$log/gpu-memory.csv" 2>&1 9>&- &
memory_monitor="$!"
stop_monitors() {
    kill "$process_monitor" "$memory_monitor" 2>/dev/null || true
    wait "$process_monitor" "$memory_monitor" || true
}
trap stop_monitors EXIT

shard() {
    "$policy_python" -u "$TH_OUT/success_shard.py" --pair "$pair" --condition "$condition" --out "$TH_OUT" "$@"
}

run_worker() {
    local workers="$1" index="$2" attempt worker_log
    for attempt in 1 2 3; do
        worker_log="$log/$pair.$condition.$workers.$index.log.attempt-$attempt"
        if shard --shards "$workers" --index "$index" > "$worker_log" 2>&1; then
            return 0
        fi
        if rg -qi 'CUDA out of memory|OutOfMemoryError|EGL_BAD_ALLOC|std::bad_alloc' "$worker_log"; then
            return 99
        fi
        printf 'Attempt %s failed, see %s\n' "$attempt" "$worker_log" >&2
    done
    return 1
}

run_condition() {
    local pair="$1" condition="$2" workers="${worker_limit[$1]}"
    local policy_python index pid rc status
    local -a pids
    if [[ "$pair" == gr00t-robocasa ]]; then
        policy_python="$TH_GR_PY"
        export PYTHONPATH="$TH_PROJECT/groot/n16/cache/overlay:$TH_PROJECT/groot/n16/upstream:$TH_PROJECT/groot/n16"
    else
        policy_python="$TH_XR_PY"
        unset PYTHONPATH
    fi

    while true; do
        state "running-success $pair $condition workers=$workers"
        status=0
        pids=()
        for ((index=0; index<workers; index++)); do
            run_worker "$workers" "$index" &
            pids+=("$!")
        done
        for pid in "${pids[@]}"; do
            if wait "$pid"; then
                continue
            else
                rc="$?"
            fi
            if [[ "$rc" = 99 && "$status" != 1 ]]; then
                status=99
            else
                status=1
            fi
        done
        if [[ "$status" = 0 ]]; then break; fi
        if [[ "$status" != 99 || "$workers" = 1 ]]; then
            printf 'Failed condition %s %s; see %s\n' "$pair" "$condition" "$log" >&2
            return 1
        fi
        workers=$((workers - 1))
        worker_limit[$pair]="$workers"
        printf '%s %s allocation failed; retrying pending keys with %s workers\n' \
            "$pair" "$condition" "$workers" >&2
    done
    shard --check-only || return
    python3 "$work/observe_additional.py" --verify "$pair" "$condition" || return
    state "verified-success $pair $condition"
}

for arm in "${schedule[@]}"; do
    read -r pair condition <<< "$arm"
    if ! run_condition "$pair" "$condition"; then
        state "failed-success $pair $condition"
        exit 1
    fi
done
stop_monitors
trap - EXIT
flock -u 9

state packaging
publication="$workspace/publication"
bundle="$publication/staged-additional-success"
manifest="$publication/staged-additional-success-manifest.json"
log_arguments=()
for run in "$logs"/success-*; do
    log_arguments+=(--logs "$run")
done
if [[ -d "$bundle" && -s "$manifest" ]]; then
    (cd "$bundle" && sha256sum -c --quiet SHA256SUMS)
else
    if ! "$TH_PLOT_PY" "$work/prepare_additional_publication.py" --results "$TH_OUT" --out "$bundle" \
            "${log_arguments[@]}" > "$manifest.tmp"; then
        state failed-packaging
        exit 1
    fi
    mv "$manifest.tmp" "$manifest"
fi
state staged-for-github
