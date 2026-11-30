#!/usr/bin/env bash
# Larger LM (lm_de_v2: d384, 6 layers, 16.8M params) vs lm_de_v0, at beam 200.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
N=tools/night4.sh
EV="--ckpt runs/ft_flow_final/final.pt --lm runs/lm_de_v2/last.pt --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet --weights 0.8,0.0,0.6 --vocab-size 543212 --max-context 16 --shortlist 24 --parts data/lex/de_parts_t4.parquet --open-heads 100000 --compound-beam 200 --novel-pen 4 --beam 200"
for d in sim543_iv sim543_oov own own_b; do
  $PY scripts/eval_context.py $EV --data data/proc/$d --save-feats runs/sw/lmv2_$d.pkl > runs/sw/lmv2_$d.txt 2>&1 &
done
bash $N evalcv lmv2_cv runs/ft_flow --lm runs/lm_de_v2/last.pt --beam 200
wait
for d in sim543_iv sim543_oov own own_b; do
  printf "%s\tapp_lmv2\t%s\t%s\n" "$(date +%H:%M)" "$d" "$($PY scripts/summ_feats.py runs/sw/lmv2_$d.pkl | sed 's/.*top-3:  //')" >> runs/sw/results.tsv
done
echo "$(date +%H:%M) queue4g finished" >> runs/sw/lane.log
