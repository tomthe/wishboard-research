"""Sweep a swipe-dependent language-model weight on cached candidate scores (eval_context.py --save-feats).

Rule: the LM weight is A_BASE, raised to A_SHORT when the swipe looks like a short word, i.e. when the
first shortlist entry (best ctc + 0.6 * prior, known before the LM runs) has at most L_MAX letters.
Optionally a smooth version: A_BASE + slope * max(0, L0 - n).

Usage: python scripts/sweep_lmweight.py runs/lmw  (reads s5_de, sim543_iv, sim543_oov, own, own_b .pkl)
Tuned on even rows of s5_de + sim543_iv, checked on odd rows; own sets are only reported.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

NOVEL_PEN = 4.0
A_BASE = 0.8


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def first_len(d, k):
    f = d["feats"][k]
    return len(f[0][0]) if f else 99


def correct(d, k, a):
    best, bw = -1e30, None
    for (w, ctc, lf, s), nov in zip(d["feats"][k], d["novel"][k]):
        sc = ctc + a * s - (NOVEL_PEN if nov else 0.0)
        if sc > best:
            best, bw = sc, w
    return bw == d["words"][k]


def acc(d, rows, wfun):
    return float(np.mean([correct(d, k, wfun(first_len(d, k))) for k in rows])) if len(rows) else float("nan")


def main():
    root = Path(sys.argv[1])
    sets = {n: load(root / f"{n}.pkl") for n in ["s5_de", "sim543_iv", "sim543_oov", "own", "own_b"] if (root / f"{n}.pkl").exists()}
    tune = [n for n in ("s5_de", "sim543_iv") if n in sets]
    half = {n: (np.arange(0, len(d["words"]), 2), np.arange(1, len(d["words"]), 2)) for n, d in sets.items()}

    rules = {"base": lambda n: A_BASE}
    for L in (2, 3, 4, 5, 6):
        for a in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0):
            rules[f"len<={L} a={a}"] = (lambda L, a: lambda n: a if n <= L else A_BASE)(L, a)
    for L0 in (5, 6, 7, 8):
        for s in (0.1, 0.2, 0.3, 0.5):
            rules[f"smooth L0={L0} slope={s}"] = (lambda L0, s: lambda n: A_BASE + s * max(0, L0 - n))(L0, s)
    for a in (0.9, 1.0, 1.2):
        rules[f"global a={a}"] = (lambda a: lambda n: a)(a)

    base_tr = {n: acc(sets[n], half[n][0], rules["base"]) for n in tune}
    scored = []
    for name, f in rules.items():
        gain = np.mean([acc(sets[n], half[n][0], f) - base_tr[n] for n in tune])
        scored.append((gain, name))
    scored.sort(reverse=True)
    print("top rules by mean gain on the tuning halves (even rows of " + ", ".join(tune) + "):")
    show = [n for _, n in scored[:12]] + [n for n in ("global a=1.0",) if n not in [x for _, x in scored[:12]]]
    hdr = "rule".ljust(28) + "".join(f"{n + ' tr':>15}{n + ' te':>15}" for n in tune) + "".join(f"{n:>12}" for n in sets if n not in tune)
    print(hdr)
    for name in ["base"] + show:
        f = rules[name]
        row = name.ljust(28)
        for n in tune:
            row += f"{acc(sets[n], half[n][0], f):15.4f}{acc(sets[n], half[n][1], f):15.4f}"
        for n in sets:
            if n not in tune:
                row += f"{acc(sets[n], np.arange(len(sets[n]['words'])), f):12.4f}"
        print(row)


if __name__ == "__main__":
    main()
