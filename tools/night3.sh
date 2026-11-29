#!/usr/bin/env bash
# Overnight queue, part 3 (replaces lanes A and C of night_jobs.sh, which lost their jobs to a full GPU).
# One job after the other, most useful first:
#   tools/night3.sh flow      sample the generative simulator (English unseen-word set, German set)
#   tools/night3.sh queue     German encoder on generative swipes, then the unseen-word tests of all simulators
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
mkdir -p runs/night
RES=runs/night/results.tsv
LANE=$1
note() { echo "$(date +%H:%M) $*" | tee -a runs/night/lane_$LANE.log; }

train() {
  local name=$1 epochs=$2 dev=$3 spec=$4; shift 4
  if [ -f runs/$name/result.json ]; then note "train $name: exists"; return 0; fi
  note "train $name start"
  $PY scripts/train_encoder.py --train "$spec" --dev $dev --run runs/$name --epochs $epochs "$@" > runs/night/train_$name.out 2>&1
  if [ ! -f runs/$name/result.json ]; then
    note "train $name FAILED: $(tail -2 runs/night/train_$name.out | cut -c1-300)"
    printf "%s\ttrain\t%s\tFAILED\n" "$(date +%H:%M)" "$name" >> $RES
    return 1
  fi
  local acc=$(grep -o 'best dev_keyseq_acc [0-9.]*' runs/$name/log.txt | tail -1 | awk '{print $3}')
  note "train $name done: best dev key accuracy $acc"
  printf "%s\ttrain\t%s\tdev=%s\tkeyseq_acc=%s\n" "$(date +%H:%M)" "$name" "$dev" "$acc" >> $RES
}

eval_en() {
  local name=$1
  $PY scripts/eval_decode.py --ckpt runs/$name/best.pt --data data/proc/s1_dev --lang en --layout qwerty --n 4000 > runs/night/eval_en_$name.txt 2>&1
  printf "%s\teval_en\t%s\t%s\n" "$(date +%H:%M)" "$name" "$(grep -o 'top-1 [0-9.]*  top-3 [0-9.]*' runs/night/eval_en_$name.txt | head -1)" >> $RES
  note "eval_en $name: $(tail -1 $RES)"
}

eval_de() {
  local name=$1 lm=${2:-runs/lm_de_v0/last.pt}
  local tag=${name}__$(basename $(dirname $lm))
  $PY scripts/eval_context.py --ckpt runs/$name/best.pt --lm $lm --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet \
      --data data/proc/s5_de --weights 0.8,0.0,0.6 > runs/night/eval_de_$tag.txt 2>&1
  printf "%s\teval_de\t%s\tnoctx: %s\tctx: %s\n" "$(date +%H:%M)" "$tag" \
      "$(grep '^no context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" \
      "$(grep '^with context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" >> $RES
  note "eval_de $name: $(tail -1 $RES)"
}

shards() { ls $1_*.npz | paste -sd, -; }
REAL_GEO=data/proc/s1_train.npz:geo

case $LANE in
  flow)
    if [ ! -f data/sim/h_flow_enB.npz ]; then $PY scripts/sample_flowgen.py --ckpt runs/flowgen_A/last.pt --out data/sim/h_flow_enB --like data/proc/s1_train_B.npz > runs/night/gen_h_flow_enB.log 2>&1; fi
    note "h_flow_enB: $(tail -1 runs/night/gen_h_flow_enB.log | cut -c1-200)"
    if [ ! -f data/sim/de_flow.npz ]; then $PY scripts/sample_flowgen.py --ckpt runs/flowgen_A/last.pt --out data/sim/de_flow --lang de --layout qwertz --n 1000000 > runs/night/gen_de_flow.log 2>&1; fi
    note "de_flow: $(tail -1 runs/night/gen_de_flow.log | cut -c1-200)"
    ;;
  queue)
    until [ -f data/sim/de_flow.npz ] || grep -q "de_flow:" runs/night/lane_flow.log 2>/dev/null; do sleep 30; done
    sleep 20
    if [ -f data/sim/de_flow.npz ]; then
      train de_flow 16 data/proc/s5_de.npz "$REAL_GEO,data/sim/de_flow.npz" && eval_de de_flow
    fi
    if [ -f data/sim/h_flow_enB.npz ]; then
      train h_flow_B 30 data/proc/s1_dev.npz data/sim/h_flow_enB.npz && eval_en h_flow_B
    fi
    train h_chunks_B 30 data/proc/s1_dev.npz "$(shards data/sim/h_chunks_enB)" && eval_en h_chunks_B
    train h_legs_B 30 data/proc/s1_dev.npz "$(shards data/sim/h_legs_enB)" && eval_en h_legs_B
    ;;
  *) echo "unknown lane $LANE"; exit 1;;
esac
note "lane $LANE finished"
