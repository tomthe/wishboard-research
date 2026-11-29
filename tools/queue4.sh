#!/usr/bin/env bash
# First wave of short-word experiments (see tools/night4.sh).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=tools/night4.sh
bash $N evalcv base runs/ft_flow
bash $N evalfinal base runs/ft_flow_final/final.pt &
bash $N cv sw_te10 --trunc-end 0.1
bash $N cv sw_te30 --trunc-end 0.3
bash $N cv sw_tse15 --trunc-start 0.15 --trunc-end 0.15
bash $N cv sw_sr5 --short-repeat 5
bash $N cv sw_syn --base data/sim/de_short.npz --base-n 100000
bash $N cv sw_syn_te --base data/sim/de_short.npz --base-n 100000 --trunc-end 0.2
wait
echo "$(date +%H:%M) queue4 finished" >> runs/sw/lane.log
