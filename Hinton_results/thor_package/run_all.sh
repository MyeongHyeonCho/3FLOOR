#!/bin/bash
# Thor latency sweep: dense S10..S4 + the maps in maps/thor_list.txt (or LIST=core -> maps/thor_list_core.txt),
# each eager and compiled; one process per run. Resumable: finished JSONs are skipped.
#   bash run_all.sh [compile_mode=max-autotune] [iters=50] [opts=on|off|both]
#   LIST=core bash run_all.sh          # short list first (12 maps), the full list later with plain run_all.sh
# opts on (default): every config, the 10-step baseline included, runs with --exact-opts "$EXACT" (name suffix "+X").
# EXACT (default const_time = expert side only); EXACT=all adds the VLM-side options. STEPS overrides the dense list.
set -u
H=$(cd "$(dirname "$0")"; pwd)
MODE=${1:-max-autotune}; IT=${2:-50}; OPTS=${3:-on}; EXACT=${EXACT:-const_time}
STEPS=${STEPS:-"10 9 8 7 6 5 4"}
case "${LIST:-full}" in core) LF=$H/maps/thor_list_core.txt ;; full) LF=$H/maps/thor_list.txt ;; *) LF=$LIST ;; esac
OUT=$H/results_thor; mkdir -p "$OUT"
{ date; uname -a; cat /etc/nv_tegra_release 2>/dev/null; nvpmodel -q 2>/dev/null; nvidia-smi 2>/dev/null
  python -c "import torch, transformers;print('torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__)"; } > "$OUT/env.txt" 2>&1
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
for n in $STEPS; do run "S$n" --steps $n; done
for m in $(cat "$LF"); do [ -f "$H/maps/$m.json" ] && run "$m" --map "$H/maps/$m.json"; done
python "$H/table.py" "$OUT" | tee "$OUT/table.md"
