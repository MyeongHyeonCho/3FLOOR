#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../scripts/env.sh"

out="$TH_OUT/diagnostics/interleaved-e2e"
exec > >(tee -a "$out/run.log") 2>&1
unit="$(cat "$TH_OUT/logs/service-unit.txt")"
printf '[%s] Waiting for the formal Round 2 workload to finish\n' "$(date -Is)"
while systemctl --user is-active --quiet "$unit"; do
    sleep 15
done
grep -q 'Verified rollouts=528, E2E=528, action=528' "$TH_OUT/logs/report.log"
grep -q '\] Run complete$' "$TH_OUT/logs/run.log"
exec 9>"$ROBO_GPU_LOCK"
flock -w 45 9
python3 "$TH_OUT/scripts/run_identity.py" inspect > "$out/measurement-environment.json"
python3 "$TH_CODE/gpu_isolation.py"
python3 -u "$out/sample_clocks.py" "$out/clock-samples.csv" 9>&- &
clock_monitor=$!
trap 'kill "$clock_monitor" 2>/dev/null || true; wait "$clock_monitor" 2>/dev/null || true' EXIT
for pair in gr00t-robocasa xiaomi-robocasa; do
    printf '[%s] Interleaving %s\n' "$(date -Is)" "$pair"
    thor_py "$pair" "$out/replay_e2e.py" --pair "$pair"
done
kill "$clock_monitor"
wait "$clock_monitor" 2>/dev/null || true
trap - EXIT
"$TH_PLOT_PY" "$out/summarize.py" "$TH_OUT"
printf '[%s] Diagnostic complete\n' "$(date -Is)"
