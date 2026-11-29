"""Generate simulated swipes in the same format as the preprocessed real ones.

Same words as a real split, never using a word's own swipes as donors (to test the simulator):
  python scripts/synth_dataset.py --lib data/sim/legs_s1_train.npz --out data/sim/en_tstr --like data/proc/s1_train.npz
Words drawn from a frequency list:
  python scripts/synth_dataset.py --lib data/sim/legs_s1_train.npz --out data/sim/de_v1 --lang de --layout qwertz --n 1000000
Add --shard i/k to split the work over k processes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import key_sequence  # noqa: E402
from swipedec.simulator import LegLibrary  # noqa: E402

L_MAX = 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--like", help="npz of a real split: synthesise its key sequences")
    ap.add_argument("--lang", help="wordfreq language to draw words from")
    ap.add_argument("--lexicon", help="parquet with columns word, freq to draw words from (instead of --lang)")
    ap.add_argument("--layout", default="qwerty")
    ap.add_argument("--n", type=int, default=1000000)
    ap.add_argument("--vocab-size", type=int, default=300000)
    ap.add_argument("--power", type=float, default=0.7, help="sample words with probability ~ frequency**power")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim", default="legs", choices=["legs", "chunks"], help="legs: v1, one leg at a time; chunks: v2, longest real pieces")
    ap.add_argument("--word-parity", type=int, default=None, help="build the simulator only from words with even (0) / odd (1) id")
    args = ap.parse_args()
    si, sk = map(int, args.shard.split("/"))
    rng = np.random.default_rng([args.seed, si])
    if args.sim == "chunks":
        from swipedec.simulator2 import ChunkLibrary
        lib = ChunkLibrary(args.lib, args.word_parity)
    else:
        lib = LegLibrary(args.lib, args.word_parity)

    words = None
    if args.like:
        z = np.load(args.like)
        tg, tlen = z["targets"], z["target_lengths"]  # read once: indexing an NpzFile reloads the array
        rows = np.arange(len(tlen))[si::sk]
        seqs = [tg[r, : tlen[r]].tolist() for r in rows]
        # a word must not be simulated from its own swipes; with --word-parity the split already guarantees that
        excl = lib.trace_word[z["rows"][rows] if "rows" in z.files else rows] if args.word_parity is None else np.full(len(rows), -1)
    else:
        if args.lexicon:
            import polars as pl
            lx = pl.read_parquet(args.lexicon).with_columns(pl.col("word").str.to_lowercase()).group_by("word").agg(pl.col("freq").sum())
            freq = dict(zip(lx["word"].to_list(), lx["freq"].to_list()))
        else:
            import wordfreq
            freq = wordfreq.get_frequency_dict(args.lang, "best")
        top = sorted(freq.items(), key=lambda kv: -kv[1])[: args.vocab_size]
        vocab, ks, p = [], [], []
        for w, f in top:
            s = key_sequence(w, args.layout)
            if s and len(s) <= L_MAX:
                vocab.append(w); ks.append(s); p.append(f ** args.power)
        p = np.asarray(p) / np.sum(p)
        pick = rng.choice(len(vocab), size=args.n // sk, p=p)
        seqs = [ks[i] for i in pick]
        words = [vocab[i] for i in pick]
        excl = np.full(len(seqs), -1)

    t0 = time.time()
    traces, aspect = [], []
    for s, e in zip(seqs, excl):
        xy, a = lib.synth(s, rng, int(e))
        traces.append(xy); aspect.append(a)
    lengths = np.array([len(t) for t in traces], dtype=np.int32)
    offsets = np.zeros(len(traces) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tgt = np.zeros((len(seqs), L_MAX), dtype=np.int8)
    for i, s in enumerate(seqs):
        tgt[i, : len(s)] = s
    out = Path(args.out + (f"_{si}" if sk > 1 else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), xy=np.concatenate(traces), offsets=offsets, lengths=lengths, targets=tgt,
             target_lengths=np.array([len(s) for s in seqs], dtype=np.int32), aspect=np.asarray(aspect, dtype=np.float32))
    if words is not None:
        out.with_suffix(".words.txt").write_text("\n".join(words), encoding="utf-8")
    if args.sim == "chunks":
        cs = lib.chunk_stats
        print("legs by piece size: " + ", ".join(f"{k}: {v/max(cs.sum(),1):.1%}" for k, v in list(enumerate(cs))[1:-1]) + f", nearest-geometry fallback: {cs[-1]/max(cs.sum(),1):.1%}")
    tot = sum(lib.stats.values())
    print(f"shard {args.shard}: {len(traces)} swipes in {time.time()-t0:.0f}s; median length {int(np.median(lengths))}; "
          f"legs: " + ", ".join(f"{k} {v/max(tot,1):.1%}" for k, v in lib.stats.items()))


if __name__ == "__main__":
    main()
