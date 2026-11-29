"""Top-1 / top-3 with context from eval_context.py --save-feats pickles, split by word length.

Usage: python scripts/summ_feats.py runs/sw/eval_x.pkl [more.pkl ...]   (LM weight 0.8, novel penalty 4)
"""
from __future__ import annotations

import pickle
import sys

import numpy as np


def ranks(d, a=0.8, pen=4.0):
    out = []
    for k, f in enumerate(d["feats"]):
        best = {}
        for (w, c, lf, s), nov in zip(f, d["novel"][k]):
            sc = c + a * s - (pen if nov else 0.0)
            if sc > best.get(w, -1e30):
                best[w] = sc
        order = sorted(best, key=lambda w: -best[w])
        t = d["words"][k]
        out.append(order.index(t) if t in best else 99)
    return np.array(out)


def summary(d):
    r = ranks(d)
    n = np.array([len(w) for w in d["words"]])
    parts = []
    for name, m in (("all", n > 0), ("short<=4", n <= 4), ("5-7", (n >= 5) & (n <= 7)), ("long>=8", n >= 8)):
        parts.append(f"{name} {np.mean(r[m] == 0):.4f}/{np.mean(r[m] < 3):.4f} (n={m.sum()})")
    return "  ".join(parts)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        with open(p, "rb") as fh:
            print(p, " top-1/top-3: ", summary(pickle.load(fh)))
