#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

phase=${1:-run}
pairs=(gr00t-robocasa xiaomi-robocasa)

progress() {
    python3 - "$TH_OUT" <<'PY'
from pathlib import Path
import json, sys

root = Path(sys.argv[1])
arms = json.loads((root / "round2-schedule.json").read_text())
totals = [0, 0, 0]
for arm in arms:
    pair, condition = arm["pair"], arm["condition"]
    work = root / pair
    values = [len(list((work / "eval" / condition).glob("*.json")))]
    for metric in ("latency", "component"):
        path = work / metric / f"{condition}.json"
        values.append(len(json.loads(path.read_text())["samples"]) if path.is_file() else 0)
    totals = [a + b for a, b in zip(totals, values, strict=True)]
    print(f"{pair:17} {condition}  rollout {values[0]:2}/24   E2E {values[1]:2}/24   action {values[2]:2}/24")
print(f"{'ROUND2 TOTAL':24} rollout {totals[0]:2}/96   E2E {totals[1]:2}/96   action {totals[2]:2}/96")
PY
}

case "$phase" in
    progress) progress; exit 0 ;;
    check-clocks) python3 "$TH_OUT/scripts/run_identity.py" inspect; exit 0 ;;
    preflight|run|verify) ;;
    *) echo "Usage: $0 {preflight|run [fixed|dynamic-approved]|verify|progress|check-clocks}" >&2; exit 2 ;;
esac
exec > >(tee -a "$TH_OUT/logs/run.log") 2>&1
log() { printf '[%s] %s\n' "$(date -Is)" "$*"; }
exec 9>"$ROBO_GPU_LOCK"
flock -n 9 || { log 'The Thor GPU lock is already held'; exit 1; }

host_state() {
    local tag="$1"
    {
        date -Is
        nvpmodel -q --verbose
        nvidia-smi -i 0 -q
        python3 "$TH_OUT/scripts/run_identity.py" inspect
    } > "$TH_OUT/logs/host-$tag.txt" 2>&1
    nvidia-smi -i 0 -q -x > "$TH_OUT/logs/nvidia-smi-$tag.xml"
}

on_exit() {
    local result=$?
    trap - EXIT
    if [[ -n "${monitor_pid:-}" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
    fi
    host_state "$phase-end" || true
    if (( result != 0 )); then
        log "Phase $phase exited with status $result"
        progress || true
    fi
    exit "$result"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

preflight() {
    local pair
    python3 "$TH_CODE/gpu_isolation.py"
    for pair in "${pairs[@]}"; do
        log "Thor BF16 CUDA preflight $pair"
        thor_py "$pair" "$TH_OUT/scripts/accelerator_smoke.py" "$pair" \
            | tee "$TH_OUT/logs/$pair-thor-preflight.json"
    done
    "$TH_ROBO_PY" - <<'PY' | tee "$TH_OUT/logs/robocasa-thor-preflight.txt"
import mujoco
import numba
import numpy
import scipy
from OpenGL import GL
ctx = mujoco.GLContext(64, 64)
try:
    ctx.make_current()
    vendor = GL.glGetString(GL.GL_VENDOR)
    assert vendor and b"NVIDIA" in vendor, vendor
    print(mujoco.__version__, numpy.__version__, scipy.__version__, numba.__version__, vendor)
finally:
    ctx.free()
PY
    PYTHONPATH="$TH_PROJECT/xiaomi/sim-overlay:$TH_PROJECT/xiaomi/sim-source:$TH_PROJECT/xiaomi/robosuite-src" \
        "$TH_ROBO_PY" "$TH_PROJECT/xiaomi/smoke_sim.py" | tee "$TH_OUT/logs/xiaomi-egl-smoke.txt"
    log 'CUDA, BF16 FlashAttention, and NVIDIA EGL preflight passed'
}

compute() {
    local stage="$1" pair="$2"
    shift 2
    log "$stage $pair $*"
    thor_py "$pair" "$TH_CODE/thor_robocasa.py" "$stage" --out "$TH_OUT" --pair "$pair" "$@" \
        2>&1 | tee -a "$TH_OUT/logs/$pair-$stage.log"
}

thor_phase() {
    local stage="$1" pair condition order
    order="$(python3 - "$TH_OUT/round2-schedule.json" <<'PY'
import json, sys
from pathlib import Path
for arm in json.loads(Path(sys.argv[1]).read_text()):
    print(arm["pair"], arm["condition"])
PY
)"
    while read -r pair condition; do
        compute "$stage" "$pair" --condition "$condition"
    done <<< "$order"
    progress
}

verify_and_plot() {
    python3 "$TH_CODE/thor_robocasa.py" report --out "$TH_OUT" 2>&1 | tee "$TH_OUT/logs/report.log"
    python3 "$TH_OUT/scripts/check_partial_rollouts.py" --json > "$TH_OUT/verification.json.tmp"
    mv -- "$TH_OUT/verification.json.tmp" "$TH_OUT/verification.json"
    python3 "$TH_OUT/scripts/check_round2.py"
    "$TH_PLOT_PY" "$TH_CODE/plot_thor_robocasa.py" --out "$TH_OUT" \
        --style "$TH_MAP_SOURCE/plot_h100.py" 2>&1 | tee "$TH_OUT/logs/figures.log"
    progress
}

if [[ "$phase" == verify ]]; then
    verify_and_plot
    exit 0
fi
host_state "$phase-start"
if [[ "$phase" == preflight ]]; then
    preflight
    exit 0
fi

python3 "$TH_CODE/gpu_isolation.py"
test -s "$TH_OUT/logs/checkpoint-verification.txt"
python3 "$TH_PROJECT/verify_checkpoints.py" > "$TH_OUT/logs/checkpoint-verification.txt"
for entry in "gr:$TH_GR_PY" "xr:$TH_XR_PY" "sim:$TH_ROBO_PY"; do
    uv pip freeze --python "${entry#*:}" > "$TH_OUT/logs/${entry%%:*}-packages.txt"
done
python3 "$TH_OUT/scripts/run_identity.py" "${2:-fixed}"
python3 "$TH_OUT/scripts/check_baseline_environment.py"
tegrastats --interval 1000 >> "$TH_OUT/logs/tegrastats.log" 2>&1 9>&- &
monitor_pid=$!
host_state formal-start
if [[ ! -s "$TH_OUT/logs/xiaomi-egl-smoke.txt" ]]; then
    preflight
fi

python3 "$TH_OUT/scripts/check_partial_rollouts.py" | tee -a "$TH_OUT/logs/resume-validation.log"
for pair in "${pairs[@]}"; do
    if [[ -f "$TH_OUT/$pair/eval/dense/PnPCounterToCab_s000.json" ]]; then
        log "Retained validated Dense smoke $pair PnPCounterToCab_s000"
    else
        compute rollout "$pair" --condition dense --only PnPCounterToCab_s000
    fi
done
thor_phase rollout
thor_phase e2e
thor_phase component
verify_and_plot
log 'Run complete'
