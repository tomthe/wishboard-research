#!/usr/bin/env bash
# One experiment step; chains are written on the command line, e.g.
#   tools/job.sh train de_flow 16 data/proc/s5_de.npz "<train spec>" && tools/job.sh eval_de de_flow
# Every step appends a line to runs/night/results.tsv and to runs/night/lane_jobs.log.
#   train <run> <epochs> <dev_npz> <train_spec> [train_encoder.py args]
#   eval_de <run> [lm_ckpt] [extra eval_context.py args]     real FUTO German swipes, with context, fixed weights
#   eval_en <run>                                             real English dev words, no context
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8 -X faulthandler"
mkdir -p runs/night
RES=runs/night/results.tsv
note() { echo "$(date +%H:%M) $*" | tee -a runs/night/lane_jobs.log; }
cmd=$1; shift
case $cmd in
  train)
    name=$1 epochs=$2 dev=$3 spec=$4; shift 4
    if [ -f runs/$name/result.json ]; then note "train $name: exists"; exit 0; fi
    note "train $name start"
    $PY scripts/train_encoder.py --train "$spec" --dev $dev --run runs/$name --epochs $epochs "$@" > runs/night/train_$name.out 2>&1
    if [ ! -f runs/$name/result.json ] && [ -f runs/$name/best.pt ] && [ "$(grep -c '^epoch ' runs/$name/log.txt)" -ge $((epochs - 1)) ]; then
      # the process ended without its closing lines (seen twice at the very end of training): the checkpoint is still good
      acc=$(grep -o 'dev_keyseq_acc [0-9.]*' runs/$name/log.txt | awk '{print $2}' | sort -n | tail -1)
      note "train $name ended early after $(grep -c '^epoch ' runs/$name/log.txt) epochs: best dev key accuracy $acc; $(tail -2 runs/night/train_$name.out | cut -c1-200)"
      printf "%s	train	%s	dev=%s	keyseq_acc=%s	(ended before the closing lines)
" "$(date +%H:%M)" "$name" "$dev" "$acc" >> $RES
      exit 0
    fi
    if [ ! -f runs/$name/result.json ]; then
      note "train $name FAILED: $(tail -2 runs/night/train_$name.out | cut -c1-300)"
      printf "%s\ttrain\t%s\tFAILED\n" "$(date +%H:%M)" "$name" >> $RES
      exit 1
    fi
    acc=$(grep -o 'best dev_keyseq_acc [0-9.]*' runs/$name/log.txt | tail -1 | awk '{print $3}')
    note "train $name done: best dev key accuracy $acc"
    printf "%s\ttrain\t%s\tdev=%s\tkeyseq_acc=%s\n" "$(date +%H:%M)" "$name" "$dev" "$acc" >> $RES
    ;;
  eval_de)
    name=$1; lm=${2:-runs/lm_de_v0/last.pt}; shift; [ $# -gt 0 ] && shift
    tag=${name}__$(basename $(dirname $lm))
    $PY scripts/eval_context.py --ckpt runs/$name/best.pt --lm $lm --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet \
        --data data/proc/s5_de --weights 0.8,0.0,0.6 "$@" > runs/night/eval_de_$tag.txt 2>&1
    printf "%s\teval_de\t%s\tnoctx: %s\tctx: %s\n" "$(date +%H:%M)" "$tag" \
        "$(grep '^no context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" \
        "$(grep '^with context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" >> $RES
    note "eval_de $name: $(tail -1 $RES)"
    ;;
  eval_en)
    name=$1
    $PY scripts/eval_decode.py --ckpt runs/$name/best.pt --data data/proc/s1_dev --lang en --layout qwerty --n 4000 > runs/night/eval_en_$name.txt 2>&1
    printf "%s\teval_en\t%s\t%s\n" "$(date +%H:%M)" "$name" "$(grep -o 'top-1 [0-9.]*  top-3 [0-9.]*' runs/night/eval_en_$name.txt | head -1)" >> $RES
    note "eval_en $name: $(tail -1 $RES)"
    ;;
  *) echo "unknown command $cmd"; exit 1;;
esac
