#!/usr/bin/env bash
set -Eeuo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/env.sh"

pairs=(pi-libero gr00t-libero)
phase=${1:-run}

progress() {
    python3 - "$TH_OUT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
counts = [0, 0, 0]
for pair in ("pi-libero", "gr00t-libero"):
    work = root / pair
    rows = [
        len(list((work / "eval").glob("*/*.json"))),
        sum(len(json.loads(p.read_text())["samples"]) for p in (work / "latency").glob("*.json")),
        sum(len(json.loads(p.read_text())["samples"]) for p in (root / "component" / pair).glob("*.json")),
    ]
    counts = [a + b for a, b in zip(counts, rows, strict=True)]
    print(f"{pair:14} rollouts {rows[0]:3}/156   E2E {rows[1]:3}/156   action {rows[2]:3}/156")
print(f"{'TOTAL':14} rollouts {counts[0]:3}/312   E2E {counts[1]:3}/312   action {counts[2]:3}/312")
PY
}

case "$phase" in
    progress) progress; exit 0 ;;
    run|smoke|verify) ;;
    *) echo "Usage: $0 {run|smoke [pair]|verify|progress}" >&2; exit 2 ;;
esac

exec > >(tee -a "$TH_OUT/logs/run.log") 2>&1
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
exec 9>"$TH_PROJECT/thor-gpu.lock"
flock -n 9 || { log 'Another Thor GPU session holds the lock'; exit 1; }

# Measure the host state outside the timed calls. The display manager owns two
# idle graphics contexts, and the upstream isolation check rejects other clients.
host_state() {
    local phase_file=$1
    {
        date -Is
        nvpmodel -q --verbose
        if sudo -n jetson_clocks --show; then
            :
        else
            for freq in /sys/class/devfreq/{gpu-gpc-0,bwmgr}/{cur_freq,min_freq,max_freq}; do
                if [[ -r "$freq" ]]; then printf '%s %s\n' "$freq" "$(cat "$freq")"; fi
            done
        fi
        nvidia-smi -i 0 -q
    } > "$TH_OUT/logs/host-$phase_file.txt" 2>&1
    nvidia-smi -i 0 -q -x > "$TH_OUT/logs/nvidia-smi-$phase_file.xml"
}

gpu_guard() {
    python3 - "$TH_PROJECT/groot/n16/measure_latency.py" <<'PY'
import runpy, sys
runpy.run_path(sys.argv[1])["assert_isolated"]()
PY
}

smoke_pair() {
    local pair=$1 mode
    log "Smoke $pair"
    gpu_guard
    thor_py "$pair" "$TH_OUT/scripts/accelerator_smoke.py" "$pair" \
        > "$TH_OUT/logs/$pair-cuda-smoke.json" 2> "$TH_OUT/logs/$pair-cuda-smoke.stderr.log"
    mkdir -p "$TH_OUT/smoke/$pair"
    if [[ ! -d "$TH_OUT/smoke/$pair/maps" ]]; then
        cp -a "$TH_OUT/$pair/maps" "$TH_OUT/smoke/$pair/"
    fi
    for mode in dense th0.78; do
        log "Smoke $pair $mode"
        local start=$SECONDS
        thor_py "$pair" "$TH_OUT/runner.py" eval --pair "$pair" --out "$TH_OUT/smoke" \
            --condition "$mode" --only libero_spatial_t00_i00 \
            2>&1 | tee -a "$TH_OUT/logs/$pair-rollout-smoke.log"
        log "Smoke $pair $mode complete after $((SECONDS - start))s"
    done
    thor_py "$pair" "$TH_OUT/scripts/check_smoke.py" "$TH_OUT" "$pair" \
        | tee "$TH_OUT/logs/$pair-model-smoke.json"
}

validate_outputs() {
    python3 "$TH_OUT/scripts/verify.py" "$TH_OUT" | tee "$TH_OUT/logs/verification.log"
    python3 "$TH_OUT/scripts/plot.py" "$TH_OUT" | tee "$TH_OUT/logs/figures.log"
    progress
}

if [[ "$phase" == verify ]]; then
    validate_outputs
    exit 0
fi

exit_log() {
    local rc=$?
    trap - EXIT
    if [[ -n "${monitor_pid:-}" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    host_state "${phase}-end" || true
    if (( rc != 0 )); then
        log "Phase $phase exited with status $rc"
        progress || true
    fi
    exit "$rc"
}
trap exit_log EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

gpu_guard
host_state "${phase}-start"
if [[ "$phase" == smoke ]]; then
    if [[ -n "${2:-}" ]]; then
        smoke_pair "$2"
    else
        for pair in "${pairs[@]}"; do smoke_pair "$pair"; done
    fi
    exit 0
fi

tegrastats --interval 1000 >> "$TH_OUT/logs/tegrastats.log" 2>&1 9>&- &
monitor_pid=$!
for pair in "${pairs[@]}"; do
    if [[ ! -s "$TH_OUT/logs/$pair-model-smoke.json" ]]; then
        smoke_pair "$pair"
    else
        thor_py "$pair" "$TH_OUT/scripts/check_smoke.py" "$TH_OUT" "$pair" > /dev/null
    fi
done

log "Checking sources, artifact hashes, and runtime configuration"
"$HOME/.local/bin/uv" pip freeze --python "$TH_PI_PY" > "$TH_OUT/logs/pi-libero-packages.txt"
"$HOME/.local/bin/uv" pip freeze --python "$TH_GR_PY" > "$TH_OUT/logs/gr00t-libero-packages.txt"
"$HOME/.local/bin/uv" pip freeze --python "$SIM_PYTHON" > "$TH_OUT/logs/sim-packages.txt"
python3 "$TH_OUT/scripts/check_run_inputs.py" "$TH_OUT" "$TH_PROJECT"

host_state formal-start
for pair in "${pairs[@]}"; do
    gpu_guard
    log "Formal rollouts $pair"
    thor_py "$pair" "$TH_OUT/runner.py" eval --pair "$pair" --out "$TH_OUT" \
        --shard 0/1 --all-conditions 2>&1 | tee -a "$TH_OUT/logs/$pair-rollout.log"
    progress
done

for pair in "${pairs[@]}"; do
    gpu_guard
    log "E2E replay $pair"
    thor_py "$pair" "$TH_OUT/time_5090.py" --pair "$pair" --out "$TH_OUT" \
        2>&1 | tee -a "$TH_OUT/logs/$pair-e2e.log"
    thor_py "$pair" "$TH_OUT/runner.py" report --pair "$pair" --out "$TH_OUT" \
        > "$TH_OUT/logs/$pair-report.json" 2>> "$TH_OUT/logs/$pair-e2e.log"
    progress
done

for pair in "${pairs[@]}"; do
    gpu_guard
    log "Action replay $pair"
    thor_py "$pair" "$TH_OUT/component/measure_component.py" --pair "$pair" \
        2>&1 | tee -a "$TH_OUT/logs/$pair-component.log"
    progress
done

log 'Verifying the full experiment and rendering figures'
validate_outputs
log 'Run complete'
