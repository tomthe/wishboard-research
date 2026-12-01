#!/usr/bin/env bash
# Emission pruning in the lexicon search (eval_context.py --emit-prune): simulated sets with the app's
# settings (beam 150, compounds) for pruning off, -10 and -8. The cross-validated runs go through
# tools/night4.sh evalcv dec_b150_ep<N> runs/ft_flow --beam 150 --emit-prune -<N>.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
EV="--ckpt runs/ft_flow_final/final.pt --lm runs/lm_de_v0/last.pt --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet --weights 0.8,0.0,0.6 --vocab-size 543212 --max-context 16 --shortlist 24 --parts data/lex/de_parts_t4.parquet --open-heads 100000 --compound-beam 200 --novel-pen 4 --beam 150"
run() {   # name, extra args
    local name=$1; shift
    for d in sim543_iv sim543_oov; do
        $PY scripts/eval_context.py $EV "$@" --data data/proc/$d --save-feats runs/sw/${name}_$d.pkl > runs/sw/${name}_$d.txt 2>&1 &
    done
}
run b150_epoff
run b150_ep10 --emit-prune -10
run b150_ep8 --emit-prune -8
wait
for name in b150_epoff b150_ep10 b150_ep8; do
    for d in sim543_iv sim543_oov; do
        printf "%s\t%s\t%s\t%s\n" "$(date +%H:%M)" "$name" "$d" "$($PY scripts/summ_feats.py runs/sw/${name}_$d.pkl | sed 's/.*top-3:  //')" >> runs/sw/results.tsv
    done
done
echo "$(date +%H:%M) queue_prune finished" >> runs/sw/lane.log
