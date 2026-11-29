"""Learn from the corpus which word forms start compounds and which end them.

Usage: python -I scripts/build_compounds_de.py data/lex/de_counts.parquet data/lex/de_lexicon.parquet data/lex/de_compound_parts.parquet [min_types [head_min_freq]]

Every corpus word is tested for a split into modifier + head, where the head
is a known word and the modifier is a known word, possibly with a linking
element (Arbeit+s, Kind+er), a dropped -e (Schul-e) or a verb stem (Schreib-en).
A modifier form is kept only if it starts many different compounds, a head only
if it ends many: that is what makes a form productive, and it filters chance
splits. The modifier is stored in the form it actually takes inside compounds
("arbeits", "schul", "bücher"), so nothing about linking elements is hand-written
beyond the list used to recognise them.

Probabilities are on the same scale as word frequencies:
  P(compound) ~ P(modifier used as modifier) * P(head | word is a compound)
"""
import math
import sys
from collections import Counter

import polars as pl

counts_path, lex_path, out_path = sys.argv[1:4]
LINKS = ("", "s", "es", "n", "en", "e", "er", "ens", "ns")
MIN_BASE_FREQ = 300      # in ~790M tokens
MIN_TYPES = int(sys.argv[4]) if len(sys.argv) > 4 else 12           # compounds a part must occur in
HEAD_MIN_FREQ = int(sys.argv[5]) if len(sys.argv) > 5 else 2000     # a head must also be this common as a word

c = (pl.read_parquet(counts_path)
       .with_columns(pl.col("word").str.to_lowercase().alias("lw"), (pl.col("mid") + pl.col("init")).alias("n"))
       .filter(pl.col("lw").str.contains(r"^[a-zäöüß]+$"))
       .group_by("lw").agg(pl.col("n").sum(), pl.col("source").n_unique().alias("src")))
freq = dict(zip(c["lw"].to_list(), c["n"].to_list()))
nsrc = dict(zip(c["lw"].to_list(), c["src"].to_list()))
total = sum(freq.values())
base = {w for w, f in freq.items() if f >= MIN_BASE_FREQ and len(w) >= 3 and nsrc[w] >= 2}

# nouns: forms that are mostly capitalised away from sentence starts
lex = pl.read_parquet(lex_path).with_columns(pl.col("word").str.to_lowercase().alias("lw"),
                                              pl.col("word").str.contains(r"^[A-ZÄÖÜ]").alias("cap"))
noun_share = (lex.group_by("lw").agg((pl.col("freq") * pl.col("cap")).sum().alias("capf"), pl.col("freq").sum().alias("f"))
                 .with_columns((pl.col("capf") / pl.col("f")).alias("share")))
noun = {w for w, s in zip(noun_share["lw"].to_list(), noun_share["share"].to_list()) if s > 0.7}


def head_ok(h):
    if h not in base:
        return False
    return len(h) >= 4 or (len(h) == 3 and h in noun and freq[h] >= 20000)


def mod_base(m):
    """Frequency of the word a modifier form is built from, or 0."""
    best = 0
    for link in LINKS:
        stem = m[: len(m) - len(link)] if link else m
        if (not link or m.endswith(link)) and len(stem) >= 3 and stem in base:
            best = max(best, freq[stem])
    for add in ("e", "en"):                       # Schul(e)-, Schreib(en)-
        if m + add in base:
            best = max(best, freq[m + add])
    return best


def split(w):
    """Best (modifier form, head) for w, or None. Score: geometric mean of the parts' frequencies."""
    best, best_score = None, 0.0
    for i in range(3, len(w) - 2):
        h = w[i:]
        if not head_ok(h):
            continue
        fb = mod_base(w[:i])
        if fb:
            score = math.sqrt(fb * freq[h])
            if score > best_score:
                best, best_score = (w[:i], h), score
    return best


mod_types, head_types, mod_tok, head_tok = Counter(), Counter(), Counter(), Counter()
n_comp_tok = 0
examples = {}
for w, f in freq.items():
    if len(w) < 7 or f < 2:
        continue
    s = split(w)
    if s is None:
        continue
    m, h = s
    mod_types[m] += 1; head_types[h] += 1
    mod_tok[m] += f; head_tok[h] += f
    n_comp_tok += f
    examples.setdefault(m, w)

rows = []
for m, t in mod_types.items():
    # short modifiers must come from a really common word (ein-, aus-, vor-, weg-), otherwise they are noise
    if t >= (MIN_TYPES if len(m) >= 5 else 25) and (len(m) >= 5 or mod_base(m) >= 20000):
        rows.append({"form": m, "kind": "mod", "types": t, "logp": math.log(mod_tok[m] / total)})
for h, t in head_types.items():
    # a head must also live as a word of its own: "chen", "sten", "erin" are word endings that only
    # show up alone through hyphenation and typos
    if t >= MIN_TYPES and freq[h] >= 0.05 * head_tok[h] and freq[h] >= HEAD_MIN_FREQ:
        rows.append({"form": h, "kind": "head", "types": t, "logp": math.log(head_tok[h] / n_comp_tok)})
out = pl.DataFrame(rows)
out.write_parquet(out_path)
mods = out.filter(pl.col("kind") == "mod").sort("types", descending=True)
heads = out.filter(pl.col("kind") == "head").sort("types", descending=True)
print(f"{len(base):,} base words; {sum(mod_types.values()):,} corpus forms split; kept {len(mods):,} modifier forms and {len(heads):,} heads")
print("top modifiers:", ", ".join(f"{a}({b})" for a, b in zip(mods["form"][:40].to_list(), mods["types"][:40].to_list())))
print("top heads:", ", ".join(f"{a}({b})" for a, b in zip(heads["form"][:40].to_list(), heads["types"][:40].to_list())))
for probe in ("arbeits", "schul", "kinder", "bücher", "apotheken", "kranken", "anpassungs", "sortier", "geburts", "liebes"):
    r = mods.filter(pl.col("form") == probe)
    print(f"  {probe}: " + (f"{r['types'][0]} compounds, e.g. {examples.get(probe)}" if len(r) else "not a modifier"))
