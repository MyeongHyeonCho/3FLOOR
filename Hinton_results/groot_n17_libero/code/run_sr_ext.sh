#!/bin/bash
# GR00T N1.7 LIBERO-10 closed-loop SR: step reduction vs module reuse (user request 12-05 ~21:05). GPU1, memory-only gate,
# one model process (sr_server.py) serving 6 configs x 2 workers; 10 tasks x 5 seeds (3000-3004) = 50 episodes per config,
# same (task, seed) list and order for every config (paired). Resumable per episode (results/sr/<cfg>.jsonl).
E=${PROJECT_ROOT}/exp3_groot
S(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $E/STATUS; }
source ${ENV_ROOT}/env_groot.sh > /dev/null 2>&1
use_gpu 1 > /dev/null
export EXP2_GPU=1 EXP2_MEM_CAP_GIB=12 HF_HUB_OFFLINE=1
CFGS=(base4 S3 P_1 M_P1 S2 P_2); W=2; BP=5740; SEEDS=(3005 3006 3007 3008 3009 3010 3011 3012 3013 3014 3015)
TASKS=(LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket
  LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket
  KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it
  KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it
  LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate
  STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy
  LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate
  LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket
  KITCHEN_SCENE8_put_both_moka_pots_on_the_stove
  KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it)
mkdir -p $E/results/sr $E/logs/sr
S "sr-ext: START (GR00T N1.7 libero_10 closed loop, configs ${CFGS[*]}, extension to 160 episodes each (seeds 3005-3015), GPU1)"
EXP2_GPU=1 /usr/bin/python3 ${PROJECT_ROOT}/exp2_module_reuse/gpu_gate.py --wait --tag "exp3 sr (load)" > /dev/null
cd $GROOT_REPO
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $GROOT_SERVER_PY -u $E/sr_server.py --configs $(IFS=,; echo "${CFGS[*]}") --workers $W --base-port $BP --check > $E/logs/sr/server_ext.log 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null' EXIT
for _ in $(seq 900); do grep -q "SR server ready" $E/logs/sr/server_ext.log && break; kill -0 $SP 2>/dev/null || { S "sr-ext: server died (logs/sr/server_ext.log)"; exit 1; }; sleep 1; done
S "sr-ext: server ready (check passed)"
worker(){ local ci=$1 w=$2 cfg=${CFGS[$1]}; local port=$((BP + ci * W + w)); local seeds
  seeds=""; for i in "${!SEEDS[@]}"; do [ $((i % W)) -eq $w ] && seeds="$seeds ${SEEDS[$i]}"; done
  for seed in $seeds; do for tid in $(seq 0 9); do
    grep -q "\"task_id\": $tid, \"seed\": $seed," $E/results/sr/$cfg.jsonl 2>/dev/null && continue
    t0=$(date +%s); lg=$E/logs/sr/${cfg}_t${tid}_s${seed}.log
    timeout 1200 $GROOT_CLIENT_PY -u gr00t/eval/rollout_policy.py --n-episodes 1 --seed $seed --policy-client-host 127.0.0.1 \
      --policy-client-port $port --max-episode-steps 720 --env-name "libero_sim/${TASKS[$tid]}" --n-action-steps 8 --n-envs 1 > $lg 2>&1
    rc=$?; res=$(grep 'success rate:' $lg | tail -1 | grep -oE '[0-9.]+$')
    echo "{\"cfg\": \"$cfg\", \"task_id\": $tid, \"seed\": $seed, \"worker\": $w, \"rc\": $rc, \"success\": \"${res}\", \"s\": $(( $(date +%s) - t0 ))}" >> $E/results/sr/$cfg.jsonl
  done; done; }
WP=()
for ci in "${!CFGS[@]}"; do for w in $(seq 0 $((W - 1))); do worker $ci $w & WP+=($!); done; done
while :; do
  sleep 300
  S "sr-ext: progress $(for c in "${CFGS[@]}"; do n=$(cat $E/results/sr/$c.jsonl 2>/dev/null | wc -l); k=$(grep -c '"success": "1.0"' $E/results/sr/$c.jsonl 2>/dev/null); echo -n "$c $k/$n, "; done)"
  alive=0; for p in "${WP[@]}"; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive -eq 0 ] && break
done
S "sr-ext: DONE $(for c in "${CFGS[@]}"; do k=$(grep -c '"success": "1.0"' $E/results/sr/$c.jsonl); n=$(wc -l < $E/results/sr/$c.jsonl); echo -n "$c $k/$n, "; done)"
