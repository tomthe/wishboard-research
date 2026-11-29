"""Convert FUTO swipe JSONL files into compact arrays for training.

Usage: python -I scripts/prep_futo.py <in.jsonl> <out_prefix> [--layouts qwerty,qwertz]

Writes <out_prefix>.npz (traces resampled to a fixed rate, in key units, stored
flat with offsets) and <out_prefix>.parquet (word, sentence, session, ... per
swipe, row-aligned with the npz).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import clean_word, key_sequence  # noqa: E402

RATE_HZ = 60.0
T_MAX = 256
L_MAX = 48


def resample(pts):
    t = np.fromiter((p["t"] for p in pts), dtype=np.float64, count=len(pts))
    x = np.fromiter((p["x"] for p in pts), dtype=np.float64, count=len(pts))
    y = np.fromiter((p["y"] for p in pts), dtype=np.float64, count=len(pts))
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return None
    t = np.maximum.accumulate(t - t[0])
    dur = float(t[-1])
    if dur <= 0:
        n, tn = 2, np.zeros(2)
    else:
        n = int(min(T_MAX, max(2, round(dur * RATE_HZ / 1000.0) + 1)))
        tn = np.linspace(0.0, dur, n)
    xy = np.empty((n, 2), dtype=np.float32)
    xy[:, 0] = np.interp(tn, t, x) * 10.0
    xy[:, 1] = np.interp(tn, t, y) * 3.0
    np.clip(xy, -3.0, 13.0, out=xy)
    return xy, dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_prefix")
    ap.add_argument("--layouts", default="qwerty,qwertz")
    args = ap.parse_args()
    keep_layouts = set(args.layouts.split(","))

    traces, meta, targets = [], [], []
    drop = Counter()
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            layout = r.get("layout", "qwerty")
            if layout not in keep_layouts:
                drop["other_layout"] += 1
                continue
            if r.get("dual_finger"):
                drop["dual_finger"] += 1
                continue
            pts = r.get("data")
            word = clean_word(r.get("word") or "")
            if not isinstance(pts, list) or not pts or not word:
                drop["no_data"] += 1
                continue
            seq = key_sequence(word, layout)
            if not seq or len(seq) > L_MAX:
                drop["no_key_sequence"] += 1
                continue
            rs = resample(pts)
            if rs is None:
                drop["bad_points"] += 1
                continue
            xy, dur = rs
            if len(xy) < len(seq):
                drop["shorter_than_target"] += 1
                continue
            cw, ch = float(r.get("canvas_width") or 0), float(r.get("canvas_height") or 0)
            aspect = (cw / 10.0) / (ch / 3.0) if cw > 0 and ch > 0 else 1.0
            traces.append(xy)
            targets.append(seq)
            meta.append({
                "id": r.get("id"), "session": r.get("session"), "word": word,
                "sentence": r.get("sentence"), "word_idx": r.get("word_idx"),
                "language": r.get("language", "en"), "layout": layout,
                "distance": r.get("distance"), "n_raw": len(pts), "dur_ms": dur,
                "aspect": aspect, "canvas_width": cw, "canvas_height": ch,
            })

    n = len(traces)
    lengths = np.array([len(t) for t in traces], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    xy_flat = np.concatenate(traces, axis=0) if n else np.zeros((0, 2), np.float32)
    tgt = np.zeros((n, L_MAX), dtype=np.int8)
    tgt_len = np.array([len(s) for s in targets], dtype=np.int32)
    for i, s in enumerate(targets):
        tgt[i, : len(s)] = s
    out = Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), xy=xy_flat, offsets=offsets, lengths=lengths,
             targets=tgt, target_lengths=tgt_len,
             aspect=np.array([m["aspect"] for m in meta], dtype=np.float32))
    pl.DataFrame(meta, infer_schema_length=None).write_parquet(out.with_suffix(".parquet"))
    print(f"{args.src}: kept {n}, dropped {dict(drop)}; "
          f"median len {int(np.median(lengths)) if n else 0}, "
          f"at T_MAX {int((lengths == T_MAX).sum())}")


if __name__ == "__main__":
    main()
