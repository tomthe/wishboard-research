#!/usr/bin/env bash
# Wider beams: cross-validated (no compounds), then the app's full settings (with compounds) on the
# simulated and own sets, beam 100 vs 200 vs 300.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
N=tools/night4.sh
until grep -q "queue4c finished" runs/sw/lane.log 2>/dev/null; do sleep 30; done
bash $N evalcv dec_b300 runs/ft_flow --beam 300
bash $N evalcv dec_b500 runs/ft_flow --beam 500
EV="--ckpt runs/ft_flow_final/final.pt --lm runs/lm_de_v0/last.pt --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet --weights 0.8,0.0,0.6 --vocab-size 543212 --max-context 16 --shortlist 24 --parts data/lex/de_parts_t4.parquet --open-heads 100000 --compound-beam 200 --novel-pen 4"
for b in 200 300; do
  for d in sim543_iv sim543_oov own own_b; do
    $PY scripts/eval_context.py $EV --beam $b --data data/proc/$d --save-feats runs/sw/app_b${b}_$d.pkl > runs/sw/app_b${b}_$d.txt 2>&1 &
  done
  wait
  for d in sim543_iv sim543_oov own own_b; do
    printf "%s\tapp_b%s\t%s\t%s\n" "$(date +%H:%M)" "$b" "$d" "$($PY scripts/summ_feats.py runs/sw/app_b${b}_$d.pkl | sed 's/.*top-3:  //')" >> runs/sw/results.tsv
  done
  echo "$(date +%H:%M) evalfinal app beam $b done" >> runs/sw/lane.log
done
for d in sim543_iv sim543_oov own own_b; do
  printf "%s\tapp_b100\t%s\t%s\n" "$(date +%H:%M)" "$d" "$($PY scripts/summ_feats.py runs/lmw/$d.pkl | sed 's/.*top-3:  //')" >> runs/sw/results.tsv
done
echo "$(date +%H:%M) queue4d finished" >> runs/sw/lane.log
