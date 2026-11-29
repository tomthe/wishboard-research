"""Count cased German word forms in the downloaded corpora.

Counts are kept separately for sentence-initial and other positions, because
only the latter show a word's true capitalisation, and separately per source,
so that typos and OCR errors (which rarely recur across sources) can be dropped.

Usage: python -I scripts/count_words_de.py data/lex/de_counts.parquet
"""
from __future__ import annotations

import gzip
import io
import re
import sys
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
WORD = re.compile(r"[A-Za-zÄÖÜäöüß]+(?:[-'’][A-Za-zÄÖÜäöüß]+)*")
SENT_END = re.compile(r"[.!?:…]")  # in the gap before a word: that word starts a sentence
# pre-1996 spellings: lines containing them teach the wrong orthography
OLD = re.compile(r"\b(?:da|mu|Schlu|Flu|Ku|Ha|na|Proze|Stre|gewi|bi|Ri|Schu|Genu|Abschlu|Einflu|Beschlu|Entschlu|Anschlu|Verschlu|Ausschlu)ß\b"
                 r"|\b(?:mußt|mußte|läßt|laßt|faßt|paßt|bißchen|wußte|gewußt|müßt|bewußt|häßlich|eßt|ißt|vergißt|mißt)\w*", re.I)
BATCH = 100_000


def count_batch(lines):
    mid, init = Counter(), Counter()
    for line in lines:
        if OLD.search(line):
            continue
        prev_end = 0
        first = True
        for m in WORD.finditer(line):
            w = m.group()
            if first or SENT_END.search(line[prev_end:m.start()]):
                init[w] += 1
            else:
                mid[w] += 1
            first = False
            prev_end = m.end()
    return mid, init


def batches(line_iter):
    buf = []
    for line in line_iter:
        buf.append(line)
        if len(buf) >= BATCH:
            yield buf
            buf = []
    if buf:
        yield buf


def leipzig_lines(path):
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if member.name.endswith("-sentences.txt"):
                for raw in io.TextIOWrapper(tf.extractfile(member), encoding="utf-8", errors="replace"):
                    yield raw.split("\t", 1)[-1].rstrip("\n")


def gz_lines(path):
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.rstrip("\n")


def bz2_tsv_lines(path, col):
    import bz2
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > col:
                yield parts[col]


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data" / "raw"
    sources = {
        "news": lambda: leipzig_lines(raw / "leipzig" / "deu_news_2024_1M.tar.gz"),
        "newscrawl": lambda: leipzig_lines(raw / "leipzig" / "deu_newscrawl-public_2019_1M.tar.gz"),
        "wiki": lambda: leipzig_lines(raw / "leipzig" / "deu_wikipedia_2021_1M.tar.gz"),
        "web": lambda: leipzig_lines(raw / "leipzig" / "deu-de_web_2021_1M.tar.gz"),
        "tatoeba": lambda: bz2_tsv_lines(raw / "tatoeba" / "deu_sentences.tsv.bz2", 2),
        "subtitles": lambda: gz_lines(raw / "opensubtitles" / "de.txt.gz"),
    }
    frames = []
    with Pool(48) as pool:
        for name, lines in sources.items():
            mid, init = Counter(), Counter()
            n = 0
            for m, i in pool.imap_unordered(count_batch, batches(lines()), chunksize=1):
                mid.update(m)
                init.update(i)
                n += 1
            words = sorted(set(mid) | set(init))
            frames.append(pl.DataFrame({"word": words, "source": [name] * len(words),
                                        "mid": [mid.get(w, 0) for w in words], "init": [init.get(w, 0) for w in words]}))
            print(f"{name}: ~{n * BATCH / 1e6:.1f}M lines, {sum(mid.values()) + sum(init.values()):,} tokens, {len(words):,} distinct forms", flush=True)
    pl.concat(frames).write_parquet(out)


if __name__ == "__main__":
    main()
