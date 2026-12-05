#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p logs
group=$1
case "$group" in
    0) tasks=(PnPCounterToCab PnPCabToCounter PnPCounterToSink PnPSinkToCounter PnPCounterToMicrowave PnPMicrowaveToCounter PnPCounterToStove PnPStoveToCounter);;
    1) tasks=(OpenSingleDoor CloseSingleDoor OpenDoubleDoor CloseDoubleDoor OpenDrawer CloseDrawer TurnOnStove TurnOffStove);;
    2) tasks=(TurnOnSinkFaucet TurnOffSinkFaucet TurnSinkSpout CoffeeSetupMug CoffeeServeMug CoffeePressButton TurnOnMicrowave TurnOffMicrowave);;
    *) exit 2;;
esac
shift
for mode in "$@"; do
    xr_sim run_sim.py --variant "$mode" --seeds 0 --tasks "${tasks[@]}" > "logs/${mode}_${group}.log" 2>&1
done
