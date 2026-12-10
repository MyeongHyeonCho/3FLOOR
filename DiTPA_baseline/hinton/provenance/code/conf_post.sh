#!/bin/bash
# Post-eval serial-vs-parallel conformance on the SAME GPU (GPU0 and GPU1 give different outputs for the same input).
# For each GPU g that has fewer than 3 same-GPU conformance episodes among the existing conf dirs, pick 3 evaluation
# episodes that the parallel eval ran on g (first / middle / last by unit order), run them serially on g with
# dense + the largest map (one worker; launched only when free memory >= need + margin, polled every 20 s so the
# pools do not starve it; memory cap = the eval pool cap = NEED), then re-run report.py with every conf dir.
#   conf_post.sh PAIR NEED_GIB [WAIT_LINE]   (WAIT_LINE: wait for this STATUS line first, e.g. "exp5 PAIR: ALL DONE")
PAIR=$1; NEED=${2:-10}; WAIT_LINE=$3
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
if [ $PAIR = pi-libero ]; then W=$D/work/pi05; else W=$D/work/$PAIR; fi
M=$D/maps/$PAIR; OUT=$D/results/$PAIR; PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
[ -n "$WAIT_LINE" ] && until grep -qF "$WAIT_LINE" STATUS; do sleep 60; done
[ $(ls $W/eval/done | wc -l) -ge $(ls $W/eval/units | wc -l) ] || { S "exp5 $PAIR conf_post: eval incomplete, skipped"; exit 1; }
CONDS=$(ls $M | grep -E "^ditpa_d[0-9]+\.json$" | sed 's/\.json//' | sort -t d -k3 -nr | tr '\n' ' ')
MAIN=$(echo $CONDS | cut -d' ' -f1)
for g in 0 1; do
  C=$W/conf_post_g$g
  $PY3 - "$W" "$g" "$MAIN" "$C" <<'EOF' || continue
import json, sys
from pathlib import Path
W, g, main, C = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
def gpu_of(f):
    return str(json.loads(f.read_text()).get("gpu_index"))
ev = {f.stem: gpu_of(f) for f in sorted((W / "eval/out/dense").glob("*.json"))}
strip = lambda u: u.split("_", 1)[1] if u[:3].isdigit() else u
ev_by_ep = {strip(u): gg for u, gg in ev.items()}
have = 0
for cdir in sorted(W.glob("conf_g*")) + sorted(W.glob("conf_post_g*")):
    for f in (cdir / "out/dense").glob("*.json"):
        if gpu_of(f) == g and ev_by_ep.get(strip(f.stem)) == g and cdir != C:
            have += 1
if C.exists():
    print(f"GPU{g}: {C.name} exists ({len(list((C / 'done').glob('*')))}/{len(list((C / 'units').glob('*')))} done)")
    sys.exit(0)
if have >= 3:
    print(f"GPU{g}: {have} same-GPU conformance episodes already, nothing to add")
    sys.exit(1)
mine = sorted(u for u, gg in ev.items() if gg == g)
if not mine:
    print(f"GPU{g}: no evaluation episode ran on this GPU")
    sys.exit(1)
pick = list(dict.fromkeys([mine[0], mine[len(mine) // 2], mine[-1]]))
for s in ("units", "claims", "done", "out"):
    (C / s).mkdir(parents=True, exist_ok=True)
for u in pick:
    spec = json.loads((W / "eval/units" / f"{u}.json").read_text())
    spec["conditions"] = ["dense", main]
    (C / "units" / f"{u}.json").write_text(json.dumps(spec))
print(f"GPU{g}: {have} same-GPU conformance episodes so far; added {pick}")
EOF
  n=$(ls $C/units | wc -l)
  S "exp5 $PAIR conf_post GPU$g: serial run of $n eval episodes that ran on GPU$g ($(ls $C/units | tr '\n' ' '))"
  for i in $(seq 1 2000); do
    [ $(ls $C/done | wc -l) -ge $n ] && break
    margin=$($PY3 -c "import sys; sys.path.insert(0,'$D'); import claims; print(6 if claims.other_users_on_gpu($g) else 2)")
    while [ "$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)" -lt $(( (NEED+margin)*1024 + 512 )) ]; do sleep 20; done
    rm -f $C/claims/*
    ( export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1) \
        EXP5_GPU=$g EXP5_NEED_GIB=$NEED EXP5_MEM_CAP_GIB=$NEED EXP2_MEM_CAP_GIB=$NEED
      if [ $PAIR = pi-libero ]; then
        source ${ENV_ROOT}/env_pi05.sh > /dev/null 2>&1; cd $D
        export CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$([ $g = 1 ] && echo 0 || echo 1)
        python -u pi05_worker.py --work $C --maps $M
      else
        $D/run_th_worker.sh $PAIR $C --maps $M
      fi ) >> logs/conf_post_${PAIR}_g${g}.log 2>&1
    [ $(ls $C/done | wc -l) -ge $n ] && break
    tail -5 logs/conf_post_${PAIR}_g${g}.log | grep -q "out of memory" \
      || { S "exp5 $PAIR conf_post GPU$g: worker failed (logs/conf_post_${PAIR}_g${g}.log)"; break; }
    sleep 30
  done
done
CONFS=$(ls -d $W/conf_g* $W/conf_post_g* 2>/dev/null | grep -v unused | tr '\n' ' ')
$PY3 report.py --pair $PAIR --eval $W/eval --out $OUT --conds dense $CONDS --conf $CONFS > logs/report_${PAIR}_post.log 2>&1 \
  || { S "exp5 $PAIR conf_post: report FAILED (logs/report_${PAIR}_post.log)"; exit 1; }
S "exp5 $PAIR conformance (same GPU): $($PY3 -c "
import json; c=[r for r in json.load(open('$OUT/conformance.json')) if r['same_gpu']]
print(f\"{len(c)} same-GPU serial/parallel pairs: initial obs equal {sum(r['initial_observation_equal'] for r in c)}, success equal {sum(r['success_equal'] for r in c)}, action trace equal {sum(r['action_trace_equal'] for r in c)}\")") (conf_post.sh)"
