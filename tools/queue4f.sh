#!/usr/bin/env bash
# How much would adapting to one person help (idea 3)? Fine-tune the app's encoder on the user's own swipes,
# cross-validated by sentence (5 folds; the FUTO German swipes stay in the mix), and score the held-out sentences.
# Measurement only: the app model is not chosen on these swipes.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
note() { echo "$(date +%H:%M) $*" | tee -a runs/sw/lane.log; }
EV="--lm runs/lm_de_v0/last.pt --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet --weights 0.8,0.0,0.6 --vocab-size 543212 --max-context 16 --shortlist 24 --beam 200"
summ() { $PY scripts/summ_feats.py $1 | sed 's/.*top-3:  //'; }
$PY scripts/eval_context.py --ckpt runs/ft_flow_final/final.pt $EV --data data/proc/own_all --save-feats runs/sw/pers_none.pkl > runs/sw/pers_none.txt 2>&1
printf "%s\tpersonal\tnone\t%s\n" "$(date +%H:%M)" "$(summ runs/sw/pers_none.pkl)" >> runs/sw/results.tsv
for v in "r20 --repeat 20" "r20lr3 --repeat 20 --lr 3e-4" "r20e6 --repeat 20 --epochs 6"; do
  set -- $v; name=pers_$1; shift
  if [ ! -f runs/$name/result.json ]; then
    note "personal $name start ($*)"
    $PY scripts/finetune_cv.py --init runs/ft_flow_final/final.pt --real data/proc/own_all --extra-real data/proc/s5_de.npz \
        --group-col sentence --folds 5 --base-n 0 --lr 1e-4 --run runs/$name "$@" > runs/sw/ft_$name.out 2>&1
  fi
  $PY scripts/eval_context.py --ckpt runs/ft_flow_final/final.pt --fold-ckpts runs/$name $EV --data data/proc/own_all --save-feats runs/sw/$name.pkl > runs/sw/$name.txt 2>&1
  printf "%s\tpersonal\t%s\t%s\n" "$(date +%H:%M)" "$name" "$(summ runs/sw/$name.pkl)" >> runs/sw/results.tsv
  note "evalcv $name: $(tail -1 runs/sw/results.tsv)"
done
note "queue4f finished"
