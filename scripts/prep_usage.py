"""Turn usage logs from the keyboard (normal typing, opt-in) into labelled swipes.

Usage: python -I scripts/prep_usage.py <folder with usage-*.jsonl[.gz]> data/proc/usage [--all-statuses]

The app logs each swipe with the ranked candidates and the word it committed, every word picked
from the suggestion bar afterwards ("pick"), and snapshots of the field's text ("text"). The label of a
swipe is the word that finally stood in the text where the swipe put its word:

  kept      the committed word was never changed
  picked    the user picked another candidate in the bar and kept it
  joined    the user picked the joined form of two swipes ("Flaschen" + "pfand"); label = the swiped part
  retyped   the text later shows a different word there (deleted and typed again)
  extended  the text shows the committed word with letters added ("Haus" -> "Hauses"): unsure what was swiped
  unknown   no later text snapshot could be matched

Writes <out>.npz/.parquet (same format as prep_own.py) with the statuses kept, picked, joined, retyped
(all with --all-statuses), and <out>_all.parquet with every swipe, its status, label, the committed
word and the rank of the label among the candidates, for error analysis.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_own import L_MAX, RATE_HZ, Geometry, resample  # noqa: E402
from swipedec.layouts import key_sequence  # noqa: E402

TRAIN_STATUSES = {"kept", "picked", "joined", "retyped"}
WINDOW = 250          # contexts shorter than this are the whole text before the cursor
ANCHOR = 40           # characters before the swiped word used to find it again in a later snapshot


def read_records(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass        # a line cut off when the phone died mid-write


def is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "-'’"


def word_after(text: str, pos: int) -> str:
    """The word starting at pos, after any spaces."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    end = pos
    while end < len(text) and is_word_char(text[end]):
        end += 1
    return text[pos:end].strip("-'’")


def find_final_word(ctx: str, snapshots: list[tuple[str, str]]) -> str | None:
    """The word after ctx in the latest snapshot (before, after) where ctx can be located."""
    ctx_s = ctx.rstrip()
    for before, after in reversed(snapshots):
        full = before + after
        if len(ctx) < WINDOW:
            # the context is everything before the word; a snapshot showing the whole field must start with it
            if len(before) < WINDOW and full.startswith(ctx_s):
                return word_after(full, len(ctx_s))
            if len(before) < WINDOW:
                continue
        anchor = ctx_s[-ANCHOR:]
        if len(anchor) < 8:
            continue
        i = full.rfind(anchor)
        if i >= 0:
            return word_after(full, i + len(anchor))
    return None


def label_swipe(s: dict, picks: list[dict], snapshots: list[tuple[str, str]]) -> tuple[str, str | None]:
    current = s.get("committed")
    if current is None:
        return "unknown", None
    status = "kept"
    for p in picks:
        if not p.get("ok", True):
            continue
        replaced, chosen = p["replaced"], p["chosen"]
        if " " in replaced and " " not in chosen:
            prev = replaced.split(" ")[0]
            if chosen.lower().startswith(prev.lower()) and len(chosen) > len(prev):
                current, status = chosen[len(prev):], "joined"
                continue
        current = chosen.split(" ")[-1]
        status = "picked"
    if status == "joined":
        return status, current            # the text holds the joined word, not the swiped part
    final = find_final_word(s.get("context", ""), snapshots)
    if not final:
        return ("unknown" if status == "kept" else status), (None if status == "kept" else current)
    if final == current:
        return status, current
    if final.lower().startswith(current.lower()) and len(final) > len(current):
        return "extended", final
    return "retyped", final


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    statuses = None if "--all-statuses" in sys.argv else TRAIN_STATUSES
    files = sorted(list(src.glob("usage-*.jsonl")) + list(src.glob("usage-*.jsonl.gz")))
    rows, traces, targets, meta, drop = [], [], [], [], Counter()
    seen = set()
    for f in files:
        recs = list(read_records(f))
        geoms = {r["layout_id"]: r for r in recs if r.get("type") == "layout"}
        picks = defaultdict(list)
        snaps = defaultdict(list)        # field -> [(seq, before, after)]
        for r in recs:
            t = r.get("type")
            if t == "pick":
                picks[(r["session"], r["swipe"])].append(r)
            elif t == "text":
                snaps[(r["session"], r["field"])].append((r["seq"], r["before"], r["after"]))
            elif t == "swipe" and r.get("context") is not None:
                # the text before a later swipe is a snapshot too
                snaps[(r["session"], r["field"])].append((r["seq"], r["context"], ""))
        cache = {}
        for s in recs:
            if s.get("type") != "swipe":
                continue
            key = (s["session"], s["seq"])
            if key in seen:               # the same log shared twice
                continue
            seen.add(key)
            later = sorted(x for x in snaps[(s["session"], s["field"])] if x[0] > s["seq"])
            status, label = label_swipe(s, sorted(picks[key], key=lambda p: p["seq"]), [(b, a) for _, b, a in later])
            cands = [c[0] for c in s.get("candidates", [])]
            rank = cands.index(label) if label in cands else -1
            rows.append({"session": s["session"], "seq": s["seq"], "field": s["field"], "ts": s["ts"],
                         "status": status, "label": label, "committed": s.get("committed"),
                         "rank": rank, "n_candidates": len(cands), "top": cands[0] if cands else None,
                         "decoder": s.get("decoder"), "model": s.get("model"), "context": s.get("context", "")[-80:],
                         "n_points": s.get("n_points"), "file": f.name})
            if label is None or (statuses is not None and status not in statuses):
                drop[f"status_{status}"] += 1
                continue
            lid = s.get("layout_id")
            if lid not in cache:
                try:
                    cache[lid] = Geometry(geoms[lid])
                except (KeyError, ValueError) as e:
                    cache[lid] = None
                    print("skipping layout", lid, e)
            g = cache[lid]
            if g is None or s.get("max_pointers", 1) > 1:
                drop["layout_or_multitouch"] += 1
                continue
            seq = key_sequence(label, g.name)
            pts = np.asarray(s["points"], dtype=np.float64)
            if not seq or len(seq) < 2 or len(seq) > L_MAX or len(pts) < 2:
                drop["unusable"] += 1
                continue
            xk, yk = g.to_units(pts[:, 0], pts[:, 1])
            xy, dur = resample(pts[:, 2], xk, yk)
            if len(xy) < len(seq):
                drop["shorter_than_target"] += 1
                continue
            traces.append(xy)
            targets.append(seq)
            meta.append({"session": s["session"], "seq": s["seq"], "word": label, "sentence": s.get("context", ""),
                         "word_idx": -1, "sentence_id": -1, "language": "de", "layout": g.name, "n_raw": len(pts),
                         "dur_ms": dur, "aspect": g.aspect, "device": geoms[lid].get("device"), "ts": s["ts"],
                         "status": status, "committed": s.get("committed"), "rank": rank, "model": s.get("model")})
    out.parent.mkdir(parents=True, exist_ok=True)
    allp = out.with_name(out.name + "_all.parquet")
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(allp)
    st = Counter(r["status"] for r in rows)
    print(f"{len(rows)} swipes in {len(files)} files: {dict(st)}")
    errs = [r for r in rows if r["status"] in ("picked", "retyped")]
    ok = sum(r["status"] == "kept" for r in rows)
    if ok + len(errs):
        print(f"committed word was right in {ok / (ok + len(errs)):.1%} of the labelled swipes "
              f"(kept vs picked+retyped; joined and extended left out)")
    if not traces:
        print("no usable labelled swipes; wrote only", allp)
        return
    n = len(traces)
    lengths = np.array([len(t) for t in traces], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    tgt = np.zeros((n, L_MAX), dtype=np.int8)
    for i, s in enumerate(targets):
        tgt[i, : len(s)] = s
    np.savez(out.with_suffix(".npz"), xy=np.concatenate(traces), offsets=offsets, lengths=lengths, targets=tgt,
             target_lengths=np.array([len(s) for s in targets], dtype=np.int32),
             aspect=np.array([m["aspect"] for m in meta], dtype=np.float32))
    pl.DataFrame(meta, infer_schema_length=None).write_parquet(out.with_suffix(".parquet"))
    print(f"kept {n} labelled swipes, dropped {dict(drop)}; median {int(np.median(lengths))} frames at {RATE_HZ:.0f} Hz")


if __name__ == "__main__":
    main()
