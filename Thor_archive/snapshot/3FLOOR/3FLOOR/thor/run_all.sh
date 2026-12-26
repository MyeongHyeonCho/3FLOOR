#!/bin/bash
# Thor latency sweep: dense 10/8/6/4 steps and the maps in maps/thor_list.txt (default: M_* and U_r2/4/6),
# each eager and compiled; one process per run (compile from scratch each time). Resumable: skips finished JSONs.
#   bash run_all.sh [compile_mode=max-autotune] [iters=50] [opts=on|off|both]
# opts (default on, user decision 2026-12-04): every config, the 10-step baseline included, runs with --exact-opts "$EXACT"
# (result names get a "+X" suffix); "off" = plain lerobot path; "both" runs each config twice.
# EXACT (env, default const_time = expert-side only, the scope of this project); EXACT=all adds the VLM-side options.
set -u
H=$(cd "$(dirname "$0")"; pwd)
MODE=${1:-max-autotune}; IT=${2:-50}; OPTS=${3:-on}; EXACT=${EXACT:-const_time}
OUT=$H/results_thor; mkdir -p "$OUT"
{ date; uname -a; cat /etc/nv_tegra_release 2>/dev/null; nvidia-smi 2>/dev/null; python -c "import torch;print(torch.__version__, torch.version.cuda)"; } > "$OUT/env.txt" 2>&1
run(){ base=$1; shift
  for o in off on; do
  [ "$OPTS" = both ] || [ "$OPTS" = "$o" ] || continue
  if [ "$o" = on ]; then name="${base}+X"; set -- "$@" --exact-opts "$EXACT"; else name=$base; fi
  for c in eager "$MODE"; do
    f=$OUT/${name}__${c}.json; [ -s "$f" ] && continue
    if [ "$c" = eager ]; then python "$H/measure_latency.py" "$@" --iters "$IT" --out "$f" > "$OUT/${name}__${c}.log" 2>&1
    else python "$H/measure_latency.py" "$@" --compile "$c" --iters "$IT" --out "$f" > "$OUT/${name}__${c}.log" 2>&1; fi \
      && echo "done $name $c" || echo "FAILED $name $c (see $OUT/${name}__${c}.log)"
  done; done; }
for n in 10 8 6 4; do run "S$n" --steps $n; done
if [ -s "$H/maps/thor_list.txt" ]; then LIST=$(cat "$H/maps/thor_list.txt"); else LIST="$(cd "$H/maps" && ls M_*.json 2>/dev/null | sed 's/.json//') U_r2 U_r4 U_r6"; fi
for m in $LIST; do [ -f "$H/maps/$m.json" ] && run "$m" --map "$H/maps/$m.json"; done
python "$H/table.py" "$OUT" | tee "$OUT/table.md"
