"""Simulated sentence test sets: real held-out sentences, one target word each gets a simulated swipe.

Usage: python scripts/synth_sentences.py --lib data/sim/legs_s1_train.npz --text data/text/de/leipzig.txt --last 6000 \
           --lexicon data/lex/de_lexicon.parquet --parts data/lex/de_compound_parts.parquet --out data/proc/sim_de

Writes <out>_oov (every word missing from the lexicon, 8+ letters) and <out>_iv
(one random in-lexicon word per sentence) in the same npz/parquet format as the
real swipes, so the same evaluation scripts run on them. The text must not have
been used to train the language model (the last lines of each source are its
validation part).
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import clean_word, key_sequence  # noqa: E402
from swipedec.simulator import LegLibrary  # noqa: E402

L_MAX = 48


def formable(w, mods, heads, depth=2):
    """Can w be built as modifier(s) + head from the learned part tables?"""
    for i in range(2, len(w) - 2):
        if w[:i] in mods and (w[i:] in heads or (depth > 1 and formable(w[i:], mods, heads, depth - 1))):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--last", type=int, default=6000)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--vocab-size", type=int, default=300000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    lib = LegLibrary(args.lib)
    lx = pl.read_parquet(args.lexicon).sort("freq", descending=True).head(args.vocab_size)
    known = {w.lower() for w in lx["word"].to_list()}
    parts = pl.read_parquet(args.parts)
    mods = set(parts.filter(pl.col("kind") == "mod")["form"].to_list())
    heads = set(parts.filter(pl.col("kind") == "head")["form"].to_list())
    with open(args.text, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in deque(f, maxlen=args.last)]

    sets = {"oov": [], "iv": []}
    for sent in lines:
        toks = sent.split()
        ok = []
        for i, t in enumerate(toks):
            w = clean_word(t)
            if w.isalpha() and (seq := key_sequence(w, "qwertz")) and 2 <= len(seq) <= L_MAX:
                ok.append((i, w, seq))
        iv = [x for x in ok if x[1].lower() in known]
        for i, w, seq in ok:
            if w.lower() not in known and len(w) >= 8:
                sets["oov"].append((sent, i, w, seq))
        if iv:
            i, w, seq = iv[rng.integers(len(iv))]
            sets["iv"].append((sent, i, w, seq))

    for name, items in sets.items():
        traces, aspect = [], []
        for _, _, _, seq in items:
            xy, a = lib.synth(seq, rng)
            traces.append(xy); aspect.append(a)
        lengths = np.array([len(t) for t in traces], dtype=np.int32)
        offsets = np.zeros(len(traces) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        tgt = np.zeros((len(items), L_MAX), dtype=np.int8)
        for k, it in enumerate(items):
            tgt[k, : len(it[3])] = it[3]
        out = Path(f"{args.out}_{name}")
        np.savez(out.with_suffix(".npz"), xy=np.concatenate(traces), offsets=offsets, lengths=lengths, targets=tgt,
                 target_lengths=np.array([len(it[3]) for it in items], dtype=np.int32), aspect=np.asarray(aspect, dtype=np.float32))
        pl.DataFrame({"word": [it[2] for it in items], "sentence": [it[0] for it in items], "word_idx": [it[1] for it in items],
                      "layout": ["qwertz"] * len(items), "language": ["de"] * len(items),
                      "formable": [formable(it[2].lower(), mods, heads) for it in items]}).write_parquet(out.with_suffix(".parquet"))
        fm = np.mean([formable(it[2].lower(), mods, heads) for it in items]) if items else 0
        print(f"{name}: {len(items)} target words from {len(lines)} sentences; buildable as modifier(s)+head: {fm:.1%}; e.g. {', '.join(it[2] for it in items[:12])}")


if __name__ == "__main__":
    main()
