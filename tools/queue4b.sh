#!/usr/bin/env bash
# Second wave: retrain the base encoder (de_flow recipe) with cut-short swipes, with and without the
# simulated short-word set, then fine-tune on the real German swipes as for ft_flow and score.
#   tools/queue4b.sh <name> [train_encoder.py args...]
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
name=$1; shift
note() { echo "$(date +%H:%M) $*" | tee -a runs/sw/lane.log; }
if [ ! -f runs/$name/result.json ]; then
  note "base $name start ($*)"
  $PY scripts/train_encoder.py --dev data/proc/s5_de.npz --run runs/$name --epochs 16 --bs 512 --lr 0.002 "$@" > runs/sw/train_$name.out 2>&1
fi
if [ ! -f runs/$name/best.pt ]; then note "base $name FAILED: $(tail -3 runs/sw/train_$name.out | cut -c1-300)"; exit 1; fi
note "base $name: $(tail -1 runs/sw/train_$name.out)"
INIT=runs/$name/best.pt bash tools/night4.sh cv ft_$name
INIT=runs/$name/best.pt bash tools/night4.sh final ft_${name}_final
note "queue4b $name finished"
