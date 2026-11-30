#!/usr/bin/env bash
# Decoder settings on the cross-validated baseline (later arguments override the app defaults in night4.sh).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=tools/night4.sh
until grep -q "sw_syn_te" runs/sw/results.tsv 2>/dev/null; do sleep 30; done
bash $N evalcv dec_b200 runs/ft_flow --beam 200
bash $N evalcv dec_ctx32 runs/ft_flow --max-context 32
bash $N evalcv dec_sl40 runs/ft_flow --shortlist 40
bash $N evalcv dec_b200_sl40_ctx32 runs/ft_flow --beam 200 --shortlist 40 --max-context 32
echo "$(date +%H:%M) queue4c finished" >> runs/sw/lane.log
