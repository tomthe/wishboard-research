"""Build the German prompt sentences for the swipe-collection app from Tatoeba.

Usage: python -I scripts/make_collect_prompts.py <deu_sentences.tsv.bz2> <out_sentences.txt> <out_ids.tsv> [--n 6000]

Input is Tatoeba's per-language export (id <TAB> lang <TAB> text), CC BY 2.0 FR.
The selection is deterministic (fixed seed) and deliberately over-samples what
is hard for a German swipe decoder: umlauts and ß, Konjunktiv forms, case
endings that differ by one neighbouring key, formal address and long compounds.
"""
from __future__ import annotations

import argparse
import bz2
import random
import re
from collections import Counter

ALLOWED = re.compile(r"^[A-Za-zÄÖÜäöüß ,.?!']+$")
WORD = re.compile(r"[A-Za-zÄÖÜäöüß']+")

# Spellings from before the 1996 reform, and Swiss ss-for-ß spellings.
OLD = re.compile(
    r"ußt|äßt|aßt|müß|[Kk]üß|(?<![eaEA])ißt|(?<![iI])eßt|(?<![FfGgRr])uß\b|(?<![eE])iß(\b|chen)|(?<![iI])eß"
    r"|\b(daß|laß|naß|Haß|Faß|Paß|blaß|kraß|Baß|Anlaß|Erlaß|Nachlaß|Einlaß|Reisepaß|verlaß)\b"
    r"|\b(Roß|Boß|goß|Schloß|schloß|genoß|beschloß|entschloß|verschloß|floß|schoß|erschoß|sproß)\b"
    r"|läß|häßl|wäßr|Fäßch|Gäßch"
    r"|\b(rauh|Schiffahrt|Stengel|plazier\w*|numerier\w*|Tip|Tips|Greuel|greulich|behende|Gemse|Quentchen|schneuzen)\b"
    r"|\b(gross|grosse[rsnm]?|grösser\w*|grösste\w*|heiss\w*|weiss|weisst|Strasse\w*|ausser\w*|schliesslich|Fuss|Füsse\w*"
    r"|Gruss|Grüsse\w*|draussen|fliess\w*|Spass|süss\w*|stösst|liess\w*|hiess\w*|bloss|sass|beisst|reisst|giesst"
    r"|schiesst|geniess\w*|vergass|mässig\w*|Mass|Fussball\w*)\b"
)
# Tatoeba German is dominated by these placeholder names; keep only a few.
NAMES = re.compile(r"\b(Tom|Toms|Maria|Marias|Mary|Marys|Johannes|John|Elke)\b")
CRUDE = re.compile(r"\b(fick\w*|Scheiß\w*|scheiß\w*|Hure\w*|Schlampe\w*|Arsch\w*|vergewaltig\w*|Wichser\w*|Nutte\w*)\b")

CATEGORIES = [
    # (name, quota, predicate on (sentence, words))
    ("konjunktiv", 1000, re.compile(r"\b([Kk]önnte|[Ww]ürde|[Hh]ätte|[Mm]üsste|[Ww]äre|[Dd]ürfte|[Mm]öchte|[Ss]ollte|[Ww]üsste|[Gg]äbe|[Kk]äme|[Gg]inge)(n|st|t)?\b")),
    ("case_endings", 1200, re.compile(r"\b([Ee]ine[mnrs]|[Dd]e[mn]|[Ii]h[mn]|[Ii]hnen|[Mm]eine[mn]|[Dd]eine[mn]|[Ss]eine[mn]|[Kk]eine[mn]|[Dd]iese[mn]|[Jj]ede[mn]|[Ii]hre[mn]|[Uu]nsere[mn]|[Ww]e[mn])\b")),
    ("formal", 600, re.compile(r"(?<=[a-zäöüß,] )(Sie|Ihnen|Ihr|Ihre|Ihren|Ihrem|Ihrer)\b")),
    ("umlaut_pairs", 700, re.compile(r"\b([Ss]chon|[Ss]chön\w*|[Kk]onnte\w*|[Ww]urde\w*|[Hh]atte\w*|[Mm]usste\w*|[Ww]ar|[Ww]aren|[Ff]ordern|[Ff]ördern|[Dd]rucken|[Dd]rücken|[Zz]ahlen|[Zz]ählen|Mutter|Mütter|Bruder|Brüder|Vater|Väter|Tochter|Töchter|[Ll]asst|[Ll]ässt|[Ff]allt|[Ff]ällt|[Tt]ragt|[Tt]rägt|[Ff]ahrt|[Ff]ährt|[Ll]osen|[Ll]ösen|Masse|Maße|Busse|Buße|[Dd]ass|[Dd]as|[Hh]ohe|Höhe|[Ss]chwul|[Ss]chwül|[Ff]uhr|[Ff]ür|[Uu]ber|[Üü]ber|[Kk]ussen|[Kk]üssen|[Mm]ussen|[Mm]üssen|[Oo]fen|[Öö]fen|Apfel|Äpfel|Laden|Läden|Garten|Gärten|[Ww]ahlen|[Ww]ählen|[Ss]agen|[Ss]ägen)\b")),
]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("`", "'").replace("´", "'")).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_sentences")
    ap.add_argument("out_ids")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    pool, seen, drop = [], set(), Counter()
    with bz2.open(args.src, "rt", encoding="utf-8", newline="") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                drop["malformed"] += 1
                continue
            sid, text = parts[0], clean(parts[2])
            if not ALLOWED.match(text):
                drop["characters"] += 1
                continue
            words = WORD.findall(text)
            if not 3 <= len(text.split(" ")) <= 10 or len(words) != len(text.split(" ")):
                drop["length"] += 1
                continue
            if not text[0].isupper() or text[-1] not in ".?!":
                drop["shape"] += 1
                continue
            if OLD.search(text):
                drop["old_or_swiss_spelling"] += 1
                continue
            if CRUDE.search(text):
                drop["crude"] += 1
                continue
            if any(len(w) > 1 and w.isupper() for w in words):
                drop["all_caps"] += 1
                continue
            key = "".join(words).lower()
            if key in seen:
                drop["duplicate"] += 1
                continue
            seen.add(key)
            pool.append((sid, text, words))

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    chosen, chosen_ids, counts = [], set(), Counter()
    name_budget = int(args.n * 0.04)

    def take(item, cat):
        nonlocal name_budget
        sid, text, _ = item
        if sid in chosen_ids:
            return False
        if NAMES.search(text):
            if name_budget <= 0:
                return False
            name_budget -= 1
        chosen.append((sid, text, cat))
        chosen_ids.add(sid)
        counts[cat] += 1
        return True

    def fill(cat, quota, pred):
        for item in pool:
            if counts[cat] >= quota or len(chosen) >= args.n:
                break
            if pred(item):
                take(item, cat)

    for name, quota, rx in CATEGORIES:
        fill(name, quota, lambda it, rx=rx: rx.search(it[1]) is not None)
    fill("umlaut_rich", 1200, lambda it: sum(any(c in w for c in "äöüÄÖÜß") for w in it[2]) >= 2)
    fill("long_compound", 500, lambda it: any(len(w) >= 14 for w in it[2]))
    fill("general", args.n, lambda it: True)

    rng.shuffle(chosen)
    with open(args.out_sentences, "w", encoding="utf-8", newline="\n") as f:
        for _, text, _ in chosen:
            f.write(text + "\n")
    with open(args.out_ids, "w", encoding="utf-8", newline="\n") as f:
        f.write("line\ttatoeba_id\tcategory\n")
        for i, (sid, _, cat) in enumerate(chosen):
            f.write(f"{i}\t{sid}\t{cat}\n")

    allw = [w for _, t, _ in chosen for w in WORD.findall(t)]
    print(f"pool {len(pool)} after filters; dropped {dict(drop)}")
    print(f"wrote {len(chosen)} sentences, {len(allw)} words, {len(set(allw))} unique; by category {dict(counts)}")
    print(f"words with umlaut/ß: {sum(any(c in w for c in 'äöüÄÖÜß') for w in allw)}; "
          f"capitalised mid-sentence: {sum(w[0].isupper() for _, t, _ in chosen for w in WORD.findall(t)[1:])}; "
          f"words >= 14 letters: {sum(len(w) >= 14 for w in allw)}")


if __name__ == "__main__":
    main()
