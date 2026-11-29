#!/usr/bin/env bash
# Second overnight wave: fine-tune encoders on the real German swipes, cross-validated by session.
#   tools/night2.sh ft <name> <init_ckpt> [finetune_cv.py args...]     one variant: tune 4 folds, score at word level
#   tools/night2.sh ftset <init_ckpt> <prefix>                          the standard set of variants on one start model
# Results are appended to runs/night/results.tsv.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
mkdir -p runs/night
RES=runs/night/results.tsv
note() { echo "$(date +%H:%M) $*" | tee -a runs/night/lane_ft.log; }

ft() {
  local name=$1 init=$2; shift 2
  local lm=${LM:-runs/lm_de_v0/last.pt}
  if [ ! -f runs/$name/result.json ]; then
    note "finetune $name start ($init $*)"
    $PY scripts/finetune_cv.py --init $init --real data/proc/s5_de --run runs/$name "$@" > runs/night/ft_$name.out 2>&1
  fi
  if [ ! -f runs/$name/result.json ]; then
    note "finetune $name FAILED: $(tail -3 runs/night/ft_$name.out | cut -c1-300)"
    printf "%s\teval_de_cv\t%s\tFAILED\n" "$(date +%H:%M)" "$name" >> $RES
    return
  fi
  note "finetune $name: $(tail -1 runs/$name/log.txt)"
  $PY scripts/eval_context.py --ckpt $init --fold-ckpts runs/$name --lm $lm --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet \
      --data data/proc/s5_de --weights 0.8,0.0,0.6 > runs/night/eval_de_$name.txt 2>&1
  printf "%s\teval_de_cv\t%s\tnoctx: %s\tctx: %s\tkeys: %s\n" "$(date +%H:%M)" "$name" \
      "$(grep '^no context' runs/night/eval_de_$name.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" \
      "$(grep '^with context' runs/night/eval_de_$name.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" \
      "$(grep -o 'all folds: .*' runs/$name/log.txt | tail -1)" >> $RES
  note "eval $name: $(tail -1 $RES)"
}

case $1 in
  ft) shift; ft "$@";;
  ftset)
    init=$2; p=$3
    ft ${p}_a $init
    ft ${p}_e $init --base-n 0 --lr 1e-4
    ft ${p}_b $init --lr 1e-4
    ft ${p}_d $init --real-geo
    ft ${p}_c $init --lr 1e-3
    ;;
  *) echo "unknown command $1"; exit 1;;
esac
note "night2 $* finished"
