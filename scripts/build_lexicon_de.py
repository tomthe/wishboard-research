"""Build the cased German word list from corpus counts.

Usage: python -I scripts/build_lexicon_de.py data/lex/de_counts.parquet data/lex/de_lexicon.parquet

A form is kept if it occurs often enough away from sentence starts and in at
least two sources (single-source forms are mostly typos, OCR errors, names of
subtitle characters). Frequency is the count away from sentence starts, where
capitalisation is trustworthy.
"""
import sys

import polars as pl

src, out = sys.argv[1], sys.argv[2]
MIN_COUNT, MIN_SOURCES, MAX_LEN = 4, 2, 40
c = pl.read_parquet(src)
lex = (c.group_by("word")
        .agg(pl.col("mid").sum().alias("freq"), pl.col("init").sum().alias("init"),
             (pl.col("mid") > 0).sum().alias("sources"))
        .filter((pl.col("freq") >= MIN_COUNT) & (pl.col("sources") >= MIN_SOURCES)
                & (pl.col("word").str.len_chars() <= MAX_LEN))
        # shouting and mixed case are not dictionary forms: keep lower, Capitalised, and short ALLCAPS (abbreviations)
        .filter(pl.col("word").str.contains(r"^(?:[a-zäöüß][a-zäöüß'’-]*|[A-ZÄÖÜ][a-zäöüß'’-]+|[A-ZÄÖÜ]{2,5}|[A-ZÄÖÜ][a-zäöüß]+-[A-ZÄÖÜ][a-zäöüß-]+)$"))
        .sort("freq", descending=True))
lex.write_parquet(out)
tot = c["mid"].sum()
print(f"{len(lex):,} cased forms kept; they cover {lex['freq'].sum() / tot:.2%} of {tot:,} non-initial tokens")
for n in (50_000, 100_000, 200_000, 300_000, 500_000):
    print(f"  top {n:,}: {lex['freq'][:n].sum() / tot:.2%}")
print(lex.head(12))
print(lex.filter(pl.col("word").str.to_lowercase().is_in(["essen", "sie", "ihnen", "strasse", "straße", "weiß", "weiss", "könnte", "konnte", "dass", "daß"])))
