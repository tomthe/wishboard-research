"""Clean the German corpora into plain text for language-model training.

Usage: python -I scripts/prep_lm_text_de.py data/text/de

Writes one file per source, one sentence or subtitle line per line, original
order kept (subtitle lines are consecutive dialogue, which is useful context).
Sentences that are used to test the keyboard are removed first: the FUTO German
swipe prompts and the Tatoeba sentences bundled in the collection app.
"""
from __future__ import annotations

import re
import sys
from multiprocessing import Pool
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from count_words_de import OLD, batches, bz2_tsv_lines, gz_lines, leipzig_lines  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = re.compile(r"^[A-Za-zÄÖÜäöüßéèêàáâçñóíúëïôû0-9 .,!?;:'\"()\-%&/€+]+$")
TRANS = str.maketrans({"„": '"', "“": '"', "”": '"', "»": '"', "«": '"', "‚": "'", "‘": "'", "’": "'", "`": "'", "´": "'",
                       "–": "-", "—": "-", "‐": "-", "…": "...", " ": " ", "\t": " "})
SPACES = re.compile(r" {2,}")
LEAD = re.compile(r"^(?:- ?)+")
KEY = re.compile(r"[^a-zäöüß ]")
HELD_OUT: frozenset = frozenset()


def match_key(s: str) -> str:
    return SPACES.sub(" ", KEY.sub("", s.lower())).strip()


def init(held):
    global HELD_OUT
    HELD_OUT = held


def clean_batch(lines):
    out = []
    for line in lines:
        s = SPACES.sub(" ", line.translate(TRANS)).strip()
        s = LEAD.sub("", s)
        if not (2 <= len(s) <= 300) or not ALLOWED.match(s) or OLD.search(s):
            continue
        letters = sum(c.isalpha() for c in s)
        if letters < 2 or sum(c.isupper() for c in s) > 0.5 * letters:
            continue  # shouting, credits, sound descriptions
        if match_key(s) in HELD_OUT:
            continue
        out.append(s)
    return "\n".join(out), len(out)


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "data" / "raw"
    held = set(match_key(s) for s in pl.read_parquet(ROOT / "data" / "proc" / "s5_de.parquet")["sentence"].unique().to_list() if s)
    prompts = ROOT / "florisboard" / "app" / "src" / "main" / "assets" / "swipe_collect" / "sentences_de.txt"
    if prompts.exists():
        held |= set(match_key(s) for s in prompts.read_text(encoding="utf-8").splitlines())
    held.discard("")
    print(f"{len(held)} test sentences held out", flush=True)
    sources = {
        "leipzig": lambda: (line for n in ("deu_news_2024_1M", "deu_newscrawl-public_2019_1M", "deu_wikipedia_2021_1M", "deu-de_web_2021_1M")
                            for line in leipzig_lines(raw / "leipzig" / f"{n}.tar.gz")),
        "tatoeba": lambda: bz2_tsv_lines(raw / "tatoeba" / "deu_sentences.tsv.bz2", 2),
        "subtitles": lambda: gz_lines(raw / "opensubtitles" / "de.txt.gz"),
    }
    with Pool(48, initializer=init, initargs=(frozenset(held),)) as pool:
        for name, lines in sources.items():
            kept = total = 0
            with open(out_dir / f"{name}.txt", "w", encoding="utf-8", newline="\n") as f:
                for text, n in pool.imap(clean_batch, batches(lines()), chunksize=1):  # imap keeps order
                    if n:
                        f.write(text + "\n")
                    kept += n
                    total += 1
            print(f"{name}: kept {kept:,} lines of ~{total * 100_000:,}", flush=True)


if __name__ == "__main__":
    main()
