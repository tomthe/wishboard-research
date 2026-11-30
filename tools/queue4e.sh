#!/usr/bin/env bash
# Noise level (other fine-tuning seeds) and two-encoder ensembles, cross-validated.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N=tools/night4.sh
bash $N evalcv ens_flow_tr runs/ft_flow --ens-fold-ckpts runs/ft_base_tr
bash $N cv seed_base_s1 --seed 1
bash $N cv seed_base_s2 --seed 2
INIT=runs/base_tr/best.pt bash $N cv seed_tr_s1 --seed 1
INIT=runs/base_tr/best.pt bash $N cv seed_tr_s2 --seed 2
bash $N evalcv ens_flow_s1 runs/ft_flow --ens-fold-ckpts runs/seed_base_s1
until grep -q "queue4b base_trs finished" runs/sw/lane.log 2>/dev/null; do sleep 30; done
bash $N evalcv ens_flow_trs runs/ft_flow --ens-fold-ckpts runs/ft_base_trs
bash $N evalcv ens_flow_tr_trs runs/ft_flow --ens-fold-ckpts runs/ft_base_tr,runs/ft_base_trs
echo "$(date +%H:%M) queue4e finished" >> runs/sw/lane.log
