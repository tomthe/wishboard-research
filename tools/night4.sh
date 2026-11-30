#!/usr/bin/env bash
# Short-word experiments (idea 2): fine-tune variants from runs/de_flow/best.pt, cross-validated on the
# real German FUTO swipes, scored with the app's decoder settings (543k words, beam 100, shortlist 24,
# context 16; no compounds, they do not matter for short words).
#   tools/night4.sh cv <name> [finetune_cv.py args...]      4 folds + word-level score  -> runs/sw/results.tsv
#   tools/night4.sh final <name> [finetune_cv.py args...]   tuned on all real swipes; scored on simulated + own sets
#   tools/night4.sh evalcv <name> <run_dir>                 score existing fold checkpoints
#   tools/night4.sh evalfinal <name> <ckpt>                 score an existing final checkpoint
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
mkdir -p runs/sw
RES=runs/sw/results.tsv
INIT=${INIT:-runs/de_flow/best.pt}
note() { echo "$(date +%H:%M) $*" | tee -a runs/sw/lane.log; }
EV="--lm runs/lm_de_v0/last.pt --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet --weights 0.8,0.0,0.6 --vocab-size 543212 --max-context 16 --shortlist 24 --beam 100"

evalcv() {
  local name=$1 dir=$2; shift 2
  $PY scripts/eval_context.py --ckpt $INIT --fold-ckpts $dir $EV "$@" --data data/proc/s5_de --save-feats runs/sw/cv_$name.pkl > runs/sw/cv_$name.txt 2>&1
  printf "%s\tcv\t%s\t%s\n" "$(date +%H:%M)" "$name" "$($PY scripts/summ_feats.py runs/sw/cv_$name.pkl | sed 's/.*top-3:  //')" >> $RES
  note "evalcv $name: $(tail -1 $RES)"
}

evalfinal() {
  local name=$1 ck=$2
  for d in sim543_iv own own_b; do
    $PY scripts/eval_context.py --ckpt $ck $EV --data data/proc/$d --save-feats runs/sw/${d}_$name.pkl > runs/sw/${d}_$name.txt 2>&1 &
  done
  wait
  for d in sim543_iv own own_b; do
    printf "%s\t%s\t%s\t%s\n" "$(date +%H:%M)" "$d" "$name" "$($PY scripts/summ_feats.py runs/sw/${d}_$name.pkl | sed 's/.*top-3:  //')" >> $RES
  done
  note "evalfinal $name done"
}

cv() {
  local name=$1; shift
  if [ ! -f runs/$name/result.json ]; then
    note "cv $name start ($*)"
    $PY scripts/finetune_cv.py --init $INIT --real data/proc/s5_de --run runs/$name --base-n 0 --lr 1e-4 "$@" > runs/sw/ft_$name.out 2>&1
  fi
  if [ ! -f runs/$name/result.json ]; then
    note "cv $name FAILED: $(tail -3 runs/sw/ft_$name.out | cut -c1-300)"
    printf "%s\tcv\t%s\tFAILED\n" "$(date +%H:%M)" "$name" >> $RES
    return
  fi
  evalcv $name runs/$name
}

final() {
  local name=$1; shift
  if [ ! -f runs/$name/final.pt ]; then
    note "final $name start ($*)"
    $PY scripts/finetune_cv.py --init $INIT --real data/proc/s5_de --run runs/$name --base-n 0 --lr 1e-4 --final "$@" > runs/sw/ft_$name.out 2>&1
  fi
  if [ ! -f runs/$name/final.pt ]; then
    note "final $name FAILED: $(tail -3 runs/sw/ft_$name.out | cut -c1-300)"
    return
  fi
  evalfinal $name runs/$name/final.pt
}

case $1 in
  cv) shift; cv "$@";;
  final) shift; final "$@";;
  evalcv) shift; evalcv "$@";;
  evalfinal) shift; evalfinal "$@";;
  *) echo "unknown command $1"; exit 1;;
esac
