#!/bin/bash
# User request 12-06 23:00: Xiaomi-RoboCasa DiTPA-tau main condition closed loop, to fill the DiTPA bar of the
# counterpart's comparison figure. Map from fit_tau_xiaomi.py: reuse step 4 only (rule A, tau 0.900-0.905).
# Fast path: only the map is run (240 episodes). The dense of each episode is the existing exp5 eval dense
# (work/xiaomi-robocasa/eval/out/dense, 182/240), copied in, and the map runs on the GPU that produced that dense:
# units are split into g0/g1 work dirs and each pool is restricted to its GPU.
D=${PROJECT_ROOT}/exp5_ditpa
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $D/STATUS; }
cd $D
PY3=/usr/bin/python3
export TH_PROJECT=${ROBOCASA_ROOT}/th
COND=ditpa_dtau0900_A
W=$D/work/xiaomi-robocasa/tau OUT=$D/results/xiaomi-robocasa/tau/closed_loop MAPS=$D/maps/xiaomi-robocasa/tau_eval_run
if [ ! -d $W/g0/units ]; then
  $PY3 - "$D" "$W" "$COND" <<'EOF' || { S "exp5 tau xiaomi: unit split FAILED"; exit 1; }
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import claims
D, W, cond = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ev = D / "work/xiaomi-robocasa/eval"
uuid_to_g = {}
import subprocess
for line in subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).splitlines():
    i, u = [x.strip() for x in line.split(",")]
    uuid_to_g[u.replace("GPU-", "")] = int(i)
specs = {0: {}, 1: {}}
for f in sorted((ev / "units").glob("*.json")):
    uid = f.stem
    spec = json.loads(f.read_text())
    dense = ev / "out" / "dense" / f"{uid}.json"
    r = json.loads(dense.read_text())
    g = uuid_to_g[r["gpu_uuid"].replace("GPU-", "")]
    assert str(g) == str(r["gpu_index"]), (uid, g, r["gpu_index"])
    specs[g][uid] = dict(spec, conditions=["dense", cond])
for g, s in specs.items():
    wg = W / f"g{g}"
    claims.write_units(wg, s)
    (wg / "out" / "dense").mkdir(parents=True, exist_ok=True)
    for uid in s:
        shutil.copy2(ev / "out" / "dense" / f"{uid}.json", wg / "out" / "dense" / f"{uid}.json")
    print(g, len(s))
EOF
fi
S "exp5 tau xiaomi (user request): pool start ($COND only, dense reused from exp5 eval; GPU0 $(ls $W/g0/units | wc -l) + GPU1 $(ls $W/g1/units | wc -l) episodes)"
pool(){ # g max
  $PY3 -u pool.py --work $W/g$1 --name xiaomi-robocasa_tau_g$1 --gpus $1 --need-gib 15 --max-per-gpu $2 --stagger 60 -- \
      $D/run_th_worker.sh xiaomi-robocasa $W/g$1 --maps $MAPS > logs/pool_xiaomi-robocasa_tau_g$1.log 2>&1; }
pool 0 4 & P0=$!
pool 1 3 & P1=$!
wait $P0; R0=$?; wait $P1; R1=$?
[ $R0 -eq 0 ] && [ $R1 -eq 0 ] || { S "exp5 tau xiaomi: pool FAILED (g0 rc $R0, g1 rc $R1)"; exit 1; }
# merge for the report
mkdir -p $W/all/units $W/all/out/dense $W/all/out/$COND
for g in 0 1; do cp -n $W/g$g/units/*.json $W/all/units/; cp -n $W/g$g/out/dense/*.json $W/all/out/dense/; cp -n $W/g$g/out/$COND/*.json $W/all/out/$COND/; done
$PY3 report.py --pair xiaomi-robocasa --eval $W/all --out $OUT --conds dense $COND > logs/report_xiaomi-robocasa_tau.log 2>&1 \
  || { S "exp5 tau xiaomi: report FAILED (logs/report_xiaomi-robocasa_tau.log)"; exit 1; }
S "exp5 tau xiaomi: DONE $($PY3 -c "
import csv; r=list(csv.DictReader(open('$OUT/summary.csv')))
print(' | '.join(f\"{x['condition']} {x['success']}/{x['episodes']} (+{x['gained']}/-{x['lost']}, p={x['mcnemar_exact_p'] or '-'}, gpu_mismatch={x['gpu_mismatched_pairs']})\" for x in r))")"
