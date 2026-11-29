"""Convert swipes recorded with the Swipe Collector app into the training/evaluation format.

Usage: python -I scripts/prep_own.py "data/own collection" data/proc/own

Reads every swipes-*.jsonl in the folder. Touch points are converted to key
units using the key rectangles logged by the app (so any screen size or
keyboard height works), then resampled to the same fixed rate as the FUTO data.
Swipes marked by a later "redo" record are dropped.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import ROWS, clean_word, key_sequence  # noqa: E402

RATE_HZ, T_MAX, L_MAX = 60.0, 256, 48
ROW_SETS = {"qwertz": ("qwertzuiop", "asdfghjkl", "yxcvbnm"), "qwerty": ROWS}


class Geometry:
    """Pixel -> key-unit mapping derived from the logged letter-key rectangles."""

    def __init__(self, layout_rec):
        keys = {k["label"]: k for k in layout_rec["keys"] if len(k["label"]) == 1 and k["label"].isalpha()}
        self.name = next((n for n, rows in ROW_SETS.items()
                          if all(ch in keys for row in rows for ch in row)
                          and self._row_order(keys, rows)), None)
        if self.name is None:
            raise ValueError(f"unsupported key layout {layout_rec.get('layout_name')}")
        rows = ROW_SETS[self.name]
        cx = lambda ch: keys[ch]["vx"] + keys[ch]["vw"] / 2
        cy = lambda ch: keys[ch]["vy"] + keys[ch]["vh"] / 2
        top = rows[0]
        self.pitch_x = (cx(top[-1]) - cx(top[0])) / (len(top) - 1)
        self.x0 = cx(top[0]) - 0.5 * self.pitch_x            # pixel x of key-unit 0
        self.pitch_y = (cy(rows[2][0]) - cy(rows[0][0])) / 2
        self.y0 = cy(rows[0][0]) - 0.5 * self.pitch_y
        self.aspect = self.pitch_x / self.pitch_y
        # how far the real key centres are from the ideal grid the models assume (in key widths)
        ideal = {ch: ((10 - len(row)) / 2 + i + 0.5, r + 0.5) for r, row in enumerate(rows) for i, ch in enumerate(row)}
        self.max_dev = max(abs((cx(ch) - self.x0) / self.pitch_x - ideal[ch][0]) for ch in ideal)

    @staticmethod
    def _row_order(keys, rows):
        return all([keys[ch]["vx"] for ch in row] == sorted(keys[ch]["vx"] for ch in row) for row in rows)

    def to_units(self, x, y):
        return (x - self.x0) / self.pitch_x, (y - self.y0) / self.pitch_y


def resample(t, x, y):
    t = np.maximum.accumulate(t - t[0])
    dur = float(t[-1])
    n = 2 if dur <= 0 else int(min(T_MAX, max(2, round(dur * RATE_HZ / 1000.0) + 1)))
    tn = np.linspace(0.0, dur, n)
    return np.stack([np.interp(tn, t, x), np.interp(tn, t, y)], 1).astype(np.float32), dur


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    traces, targets, meta, drop = [], [], [], Counter()
    for f in sorted(src.glob("swipes-*.jsonl")):
        recs = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        geoms = {r["layout_id"]: r for r in recs if r["type"] == "layout"}
        redone = {r["redo_of_seq"] for r in recs if r["type"] == "redo"}
        cache = {}
        for r in recs:
            if r["type"] != "swipe":
                continue
            if r["seq"] in redone:
                drop["redone"] += 1
                continue
            if r["layout_id"] not in cache:
                try:
                    cache[r["layout_id"]] = Geometry(geoms[r["layout_id"]])
                except (KeyError, ValueError) as e:
                    cache[r["layout_id"]] = None
                    print("skipping layout", r["layout_id"], e)
            g = cache[r["layout_id"]]
            if g is None or r.get("max_pointers", 1) > 1:
                drop["layout_or_multitouch"] += 1
                continue
            word = clean_word(r["target"])
            seq = key_sequence(word, g.name)
            pts = np.asarray(r["points"], dtype=np.float64)
            if not seq or len(seq) > L_MAX or len(pts) < 2:
                drop["unusable"] += 1
                continue
            xk, yk = g.to_units(pts[:, 0], pts[:, 1])
            xy, dur = resample(pts[:, 2], xk, yk)
            if len(xy) < len(seq):
                drop["shorter_than_target"] += 1
                continue
            traces.append(xy)
            targets.append(seq)
            meta.append({"session": r["session"], "seq": r["seq"], "word": word, "sentence": r["sentence"], "word_idx": r["word_idx"],
                         "sentence_id": r["sentence_id"], "language": "de", "layout": g.name, "n_raw": len(pts), "dur_ms": dur,
                         "aspect": g.aspect, "device": geoms[r["layout_id"]].get("device"), "ts": r["ts"]})
        for lid, g in cache.items():
            if g:
                print(f"{f.name}: layout {lid} = {g.name}, key pitch {g.pitch_x:.1f} x {g.pitch_y:.1f} px, "
                      f"largest offset from the ideal key grid {g.max_dev:.2f} key widths")
    n = len(traces)
    lengths = np.array([len(t) for t in traces], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tgt = np.zeros((n, L_MAX), dtype=np.int8)
    for i, s in enumerate(targets):
        tgt[i, : len(s)] = s
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), xy=np.concatenate(traces), offsets=offsets, lengths=lengths, targets=tgt,
             target_lengths=np.array([len(s) for s in targets], dtype=np.int32),
             aspect=np.array([m["aspect"] for m in meta], dtype=np.float32))
    pl.DataFrame(meta).write_parquet(out.with_suffix(".parquet"))
    print(f"kept {n} swipes, dropped {dict(drop)}; median {int(np.median(lengths))} frames at {RATE_HZ:.0f} Hz, "
          f"median raw rate {np.median([m['n_raw'] / max(m['dur_ms'], 1) * 1000 for m in meta]):.0f} Hz")


if __name__ == "__main__":
    main()
