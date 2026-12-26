#!/usr/bin/env bash
set -Eeuo pipefail
out="$(cd "$(dirname "$0")/.." && pwd)"
source "$(cat "$out/source-run.txt")/scripts/env.sh"
code="$out/code"
export LIBERO_PUBLIC_SNAPSHOTS="$code/dense-input-sha256.json"

if [[ ${1:-run} == progress ]]; then
    for pair in pi-libero gr00t-libero; do
        for pass in plain profiled; do
            directory="$out/$pair/$pass"
            files=()
            if [[ -d $directory ]]; then
                shopt -s nullglob
                files=("$directory"/repeat-*.json)
                shopt -u nullglob
            fi
            printf '%-17s %-9s complete sweeps %d/3\n' "$pair" "$pass" "${#files[@]}"
        done
    done
    exit 0
fi

exec > >(tee -a "$out/logs/run.log") 2>&1
exec 9>"$TH_PROJECT/thor-gpu.lock"
flock -n 9
monitor=()
finish() {
    local status=$?
    trap - EXIT
    if (( ${#monitor[@]} )); then
        kill "${monitor[@]}" 2>/dev/null || true
        wait "${monitor[@]}" 2>/dev/null || true
    fi
    python3 "$code/clocks.py" inspect > "$out/logs/clock-limits-end.json" || true
    printf '[%s] replay process exit %d\n' "$(date -Is)" "$status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

python3 "$code/clocks.py" fixed > "$out/logs/clock-limits-start.json.tmp"
if [[ -s $out/logs/clock-limits-start.json ]]; then
    cmp "$out/logs/clock-limits-start.json" "$out/logs/clock-limits-start.json.tmp"
fi
mv "$out/logs/clock-limits-start.json.tmp" "$out/logs/clock-limits-start.json"
python3 "$HOME/3floor-thor-robocasa/runs/robocasa-round2-seed0-20261206-180253/code/gpu_isolation.py"
if [[ ! -e $out/logs/host-start.txt ]]; then
    { date -Is; nvpmodel -q --verbose; nvidia-smi -i 0 -q; } > "$out/logs/host-start.txt" 2>&1
    sha256sum "$code/"*.py "$TH_OUT/runner.py" "$TH_OUT/time_5090.py" > "$out/logs/code-sha256.txt"
fi
python3 -u "$code/clocks.py" sample "$out/logs/clocks.csv" 9>&- &
monitor+=("$!")
tegrastats --interval 1000 >> "$out/logs/tegrastats.log" 2>&1 9>&- &
monitor+=("$!")
for pair in pi-libero gr00t-libero; do
    printf '[%s] %s fixed-clock replay\n' "$(date -Is)" "$pair"
    thor_py "$pair" "$code/replay.py" --pair "$pair" --out "$out"
    kill -0 "${monitor[0]}"
done
printf '[%s] Fixed-clock replays complete\n' "$(date -Is)"
