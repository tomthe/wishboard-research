#!/usr/bin/env bash
# Overnight experiment lanes: compare trace simulators and train German encoders.
#   tools/night_jobs.sh <lane>
# Every job appends one line to runs/night/results.tsv; a failed job does not stop the lane.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="./.venv/Scripts/python.exe -X utf8"
LIB=data/sim/legs_s1_train.npz
mkdir -p runs/night
RES=runs/night/results.tsv

note() { echo "$(date +%H:%M) $*" | tee -a runs/night/lane_$LANE.log; }

# gen <out_prefix> <shards> <synth_dataset args...>
gen() {
  local out=$1 shards=$2; shift 2
  if ls ${out}_0.npz >/dev/null 2>&1; then note "gen $out: exists"; return; fi
  note "gen $out start"
  for i in $(seq 0 $((shards - 1))); do $PY scripts/synth_dataset.py --lib $LIB --out $out --shard $i/$shards "$@" > runs/night/gen_$(basename $out)_$i.log 2>&1 & done
  wait
  note "gen $out done: $(ls ${out}_*.npz 2>/dev/null | wc -l) shards; $(grep -h 'legs by piece' runs/night/gen_$(basename $out)_0.log | cut -c1-160)"
}

# train <run_name> <epochs> <dev_npz> <train_spec> [extra args]
train() {
  local name=$1 epochs=$2 dev=$3 spec=$4; shift 4
  if [ -f runs/$name/result.json ]; then note "train $name: exists"; return; fi
  note "train $name start"
  $PY scripts/train_encoder.py --train "$spec" --dev $dev --run runs/$name --epochs $epochs "$@" > runs/night/train_$name.out 2>&1
  local acc=$(grep -o 'best dev_keyseq_acc [0-9.]*' runs/$name/log.txt | tail -1 | awk '{print $3}')
  note "train $name done: best dev key accuracy $acc"
  printf "%s\ttrain\t%s\tdev=%s\tkeyseq_acc=%s\n" "$(date +%H:%M)" "$name" "$dev" "$acc" >> $RES
}

# English word-level test on real swipes (no context)
eval_en() {
  local name=$1
  $PY scripts/eval_decode.py --ckpt runs/$name/best.pt --data data/proc/s1_dev --lang en --layout qwerty --n 4000 > runs/night/eval_en_$name.txt 2>&1
  printf "%s\teval_en\t%s\t%s\n" "$(date +%H:%M)" "$name" "$(grep -o 'top-1 [0-9.]*  top-3 [0-9.]*' runs/night/eval_en_$name.txt | head -1)" >> $RES
}

# German sentence-level test on the real FUTO German swipes (with context, case-sensitive, fixed weights)
eval_de() {
  local name=$1 lm=${2:-runs/lm_de_v0/last.pt}
  local tag=${name}__$(basename $(dirname $lm))
  $PY scripts/eval_context.py --ckpt runs/$name/best.pt --lm $lm --lm-data data/lm/de --lexicon data/lex/de_lexicon.parquet       --data data/proc/s5_de --weights 0.8,0.0,0.6 > runs/night/eval_de_$tag.txt 2>&1
  printf "%s	eval_de	%s	noctx: %s	ctx: %s
" "$(date +%H:%M)" "$tag"       "$(grep '^no context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')"       "$(grep '^with context' runs/night/eval_de_$tag.txt | grep -o 'top-1 [0-9.]*  top-3 [0-9.]*')" >> $RES
}

shards() { ls $1_*.npz | paste -sd, -; }
REAL_GEO=data/proc/s1_train.npz:geo

LANE=$1
case $LANE in
  A)  # simulators judged on English words they have never seen (simulator built from word half A, test words from half B)
    gen data/sim/h_legs_enB 16 --sim legs --word-parity 0 --like data/proc/s1_train_B.npz
    gen data/sim/h_chunks_enB 16 --sim chunks --word-parity 0 --like data/proc/s1_train_B.npz
    train h_real_B 30 data/proc/s1_dev.npz data/proc/s1_train_B.npz;        eval_en h_real_B
    train h_legs_B 30 data/proc/s1_dev.npz "$(shards data/sim/h_legs_enB)";   eval_en h_legs_B
    train h_chunks_B 30 data/proc/s1_dev.npz "$(shards data/sim/h_chunks_enB)"; eval_en h_chunks_B
    ;;
  B)  # German encoder with the longest-piece simulator (same words and recipe as the current best run)
    gen data/sim/de_v2 32 --sim chunks --lang de --layout qwertz --n 1000000
    eval_de enc_geo_synde
    for _ in $(seq 1 120); do [ -f runs/enc_geo_synde_lexwords/result.json ] && break; sleep 30; done   # let the earlier run finish first
    eval_de enc_geo_synde_lexwords
    train de_chunks 16 data/proc/s5_de.npz "$REAL_GEO,$(shards data/sim/de_v2)"; eval_de de_chunks
    ;;
  C)  # generative simulator: unseen-word test, then German encoder
    if [ ! -f data/sim/h_flow_enB.npz ]; then $PY scripts/sample_flowgen.py --ckpt runs/flowgen_A/last.pt --out data/sim/h_flow_enB --like data/proc/s1_train_B.npz > runs/night/gen_h_flow_enB.log 2>&1; fi
    if [ ! -f data/sim/de_flow.npz ]; then $PY scripts/sample_flowgen.py --ckpt runs/flowgen_A/last.pt --out data/sim/de_flow --lang de --layout qwertz --n 1000000 > runs/night/gen_de_flow.log 2>&1; fi
    note "flow samples: $(tail -1 runs/night/gen_h_flow_enB.log) / $(tail -1 runs/night/gen_de_flow.log)"
    train h_flow_B 30 data/proc/s1_dev.npz data/sim/h_flow_enB.npz; eval_en h_flow_B
    train de_flow 16 data/proc/s5_de.npz "$REAL_GEO,data/sim/de_flow.npz"; eval_de de_flow
    ;;
  LM)  # same language-model size as in the app, trained three times longer
    if [ ! -f runs/lm_de_v1/result.json ]; then $PY scripts/train_lm.py --data data/lm/de --run runs/lm_de_v1 --steps 120000 > runs/night/train_lm_de_v1.out 2>&1; fi
    note "lm_de_v1: $(tail -1 runs/lm_de_v1/log.txt | cut -c1-160)"
    eval_de enc_geo_synde runs/lm_de_v1/last.pt
    ;;
  *) echo "unknown lane $LANE"; exit 1;;
esac
note "lane $LANE finished"
