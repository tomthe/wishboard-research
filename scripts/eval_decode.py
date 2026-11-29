"""Word-level evaluation of an encoder checkpoint with lexicon beam search (no context).

Usage: python scripts/eval_decode.py --ckpt runs/enc_v0/best.pt --data data/proc/s1_dev --lang en --layout qwerty --language en
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch
import wordfreq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import key_sequence  # noqa: E402
from swipedec.lexicon import Lexicon  # noqa: E402
from swipedec.model import Encoder, SwipeSet, featurize, greedy_decode  # noqa: E402


MODE = "wordfreq"  # "wordfreq": lowercase, ß as ss (wordfreq's convention); "lower": lowercase, ß kept; "cased": exact


def norm(w):
    w = w.replace("’", "'").replace("`", "'")
    if MODE == "wordfreq":
        return w.casefold()
    return w if MODE == "cased" else w.lower()


def rank_of(cands, target, lam, initial=False):
    """Rank (0-based) of target among candidates under score = ctc + lam * log_freq, and the winner.

    `initial`: the word starts a sentence, so every candidate is shown capitalised.
    """
    if not cands:
        return None, None
    best = {}
    for w, ctc, lf in cands:
        if initial:
            w = w[:1].upper() + w[1:]
        sc = ctc + lam * lf
        if sc > best.get(w, -1e30):
            best[w] = sc
    scored = sorted(best, key=lambda w: -best[w])
    for i, w in enumerate(scored):
        if w == target:
            return i, scored[0]
    return None, scored[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="prefix of .npz/.parquet")
    ap.add_argument("--lang", default=None, help="wordfreq language for the lexicon")
    ap.add_argument("--lexicon", default=None, help="parquet with columns word, freq (instead of wordfreq)")
    ap.add_argument("--cased", action="store_true", help="score capitalisation too (needs --lexicon); sentence-initial words are capitalised by rule")
    ap.add_argument("--layout", default="qwerty", help="one layout or several, comma-separated (results pooled)")
    ap.add_argument("--language", default=None, help="keep only swipes with this language tag")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--vocab-size", type=int, default=200000)
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--add-targets", action="store_true", help="put missing target words into the lexicon (FUTO-paper style)")
    ap.add_argument("--max-distance", type=float, default=None)
    args = ap.parse_args()
    from swipedec.gpuwait import wait_for_gpu
    wait_for_gpu(3)   # other jobs share the card

    global MODE
    MODE = "cased" if args.cased else "lower" if args.lexicon else "wordfreq"
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location=dev)
    model = Encoder(ck["d"], ck["layers"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    ds = SwipeSet(args.data + ".npz", dev)
    meta = pl.read_parquet(args.data + ".parquet")
    sel = np.ones(ds.n, dtype=bool)
    layouts = args.layout.split(",")
    sel &= meta["layout"].is_in(layouts).to_numpy()
    if args.language:
        sel &= (meta["language"] == args.language).to_numpy()
    if args.max_distance is not None:
        sel &= (meta["distance"].fill_null(1e9) <= args.max_distance).to_numpy()
    rows = np.nonzero(sel)[0]
    rng = np.random.default_rng(0)
    if len(rows) > args.n:
        rows = np.sort(rng.choice(rows, args.n, replace=False))
    words = [norm(w) for w in meta["word"].gather(rows).to_list()]
    row_layout = meta["layout"].gather(rows).to_list()
    initial = [bool(args.cased and i == 0) for i in meta["word_idx"].gather(rows).to_list()]
    print(f"{args.data} layout={args.layout} language={args.language}: {len(rows)} swipes, {len(set(words))} unique words")

    # encoder pass
    logps, greedy_hit = [], 0
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            idx = torch.from_numpy(rows[i:i + 1024]).to(dev)
            xy, L, mask = ds.batch(idx)
            logp = model(featurize(xy, mask, ds.aspect[idx]), L)
            for hyp, lp, n, w, lay in zip(greedy_decode(logp, L), logp.cpu().numpy(), L.cpu().numpy(), words[i:i + 1024], row_layout[i:i + 1024]):
                logps.append(lp[:n].astype(np.float64))
                greedy_hit += hyp == key_sequence(w, lay)
    print(f"key-sequence accuracy without lexicon (greedy): {greedy_hit/len(rows):.4f}")

    # lexicon
    if args.lexicon:
        lx = pl.read_parquet(args.lexicon).select("word", "freq")
        if not args.cased:
            lx = lx.with_columns(pl.col("word").str.to_lowercase()).group_by("word").agg(pl.col("freq").sum())
        tot = lx["freq"].sum()
        freq = {w: f / tot for w, f in zip(lx["word"].to_list(), lx["freq"].to_list())}
    else:
        freq = wordfreq.get_frequency_dict(args.lang, "best")
    top = sorted(freq.items(), key=lambda kv: -kv[1])[: args.vocab_size]
    entries = [(w, math.log(f)) for w, f in top]
    floor = entries[-1][1]
    vocab = {w for w, _ in entries}
    oov = [w not in vocab for w in words]
    if args.add_targets:
        entries += [(w, floor) for w in sorted(set(words) - vocab)]
    t0 = time.time()
    lexs = {lay: Lexicon(entries, lay) for lay in layouts}
    lex = lexs[layouts[0]]
    print(f"lexicon: {len(lex.words)} words, {len(lex.children)} trie nodes, built in {time.time()-t0:.0f}s; "
          f"target tokens not in the {args.vocab_size}-word list: {np.mean(oov):.4f}")

    t0 = time.time()
    cands = [lexs[lay].decode(lp, args.beam) for lp, lay in zip(logps, row_layout)]
    print(f"decode: {(time.time()-t0)/len(rows)*1000:.1f} ms/swipe (Python reference)")

    # tune the frequency weight on even rows, report on odd rows
    ev = list(range(0, len(rows), 2))
    od = list(range(1, len(rows), 2))
    best_lam, best_acc = 0.0, -1.0
    for lam in np.arange(0.0, 2.01, 0.1):
        acc = np.mean([rank_of(cands[i], words[i], lam, initial[i])[0] == 0 for i in ev])
        if acc > best_acc:
            best_lam, best_acc = float(lam), acc
    res = [rank_of(cands[i], words[i], best_lam, initial[i]) for i in od]
    top1 = np.mean([r[0] == 0 for r in res])
    top3 = np.mean([r[0] is not None and r[0] < 3 for r in res])
    top10 = np.mean([r[0] is not None and r[0] < 10 for r in res])
    raw = np.mean([rank_of(cands[i], words[i], 0.0, initial[i])[0] == 0 for i in od])
    print(f"frequency weight {best_lam:.1f} (tuned on the other half); n={len(od)}")
    print(f"top-1 {top1:.4f}  top-3 {top3:.4f}  top-10 {top10:.4f}   (top-1 without frequency: {raw:.4f})")

    # why top-1 fails
    cat = Counter()
    examples = {}
    for i, (rank, win) in zip(od, res):
        w = words[i]
        if rank == 0:
            continue
        if w not in lex.words and not (initial[i] and (w[:1].lower() + w[1:]) in lex.words):
            c = "target not in lexicon"
        elif win.lower() == w.lower():
            c = "right word, wrong capitalisation"
        elif rank is None:
            c = "target fell out of the beam"
        elif key_sequence(win, row_layout[i]) == key_sequence(w, row_layout[i]):
            c = "lost to a word with the identical key sequence"
        else:
            c = "lost to a different key sequence"
        cat[c] += 1
        examples.setdefault(c, []).append(f"{w}->{win}")
    n_err = sum(cat.values())
    for c, k in cat.most_common():
        print(f"  {k/len(od):.4f} of swipes ({k/max(n_err,1):.0%} of errors): {c}; e.g. {', '.join(examples[c][:12])}")


if __name__ == "__main__":
    main()
