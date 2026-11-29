"""Key geometry and the mapping from words to key sequences.

Coordinates are in "key units": x in [0, 10] (key widths), y in [0, 3] (rows).
The encoder predicts key *slots*, named after the letter the key carries on
QWERTY. A layout that only relabels keys (QWERTZ swaps y and z) therefore
needs no retraining, only a different letter -> slot table.
"""
from __future__ import annotations

import unicodedata

ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
SLOT_LETTERS = "abcdefghijklmnopqrstuvwxyz"
BLANK = 0
N_CLASSES = 1 + len(SLOT_LETTERS)

# letter on this layout -> QWERTY letter printed on the same physical key
LAYOUT_RELABEL = {
    "qwerty": {},
    "qwertz": {"y": "z", "z": "y"},
}


def key_centres() -> dict[str, tuple[float, float]]:
    """Centre of each QWERTY key in key units."""
    out = {}
    for r, row in enumerate(ROWS):
        off = (10 - len(row)) / 2
        for i, ch in enumerate(row):
            out[ch] = (off + i + 0.5, r + 0.5)
    return out


def fold(word: str) -> str | None:
    """Reduce a word to the letters a finger has to visit on a 26-key layout.

    ä/ö/ü fold to a/o/u, ß to s, accents are stripped, apostrophes and hyphens
    are dropped. Returns None if the word contains something that is not on
    the letter keys at all (digits, other scripts).
    """
    w = word.lower().replace("ß", "s")
    w = unicodedata.normalize("NFKD", w)
    out = []
    for ch in w:
        if "a" <= ch <= "z":
            out.append(ch)
        elif unicodedata.combining(ch) or unicodedata.category(ch)[0] in "PS":
            continue  # accents, apostrophes, hyphens, attached punctuation
        else:
            return None
    return "".join(out)


def clean_word(word: str) -> str:
    """Strip punctuation glued to the edges of a prompted word ("However," -> "However")."""
    i, j = 0, len(word)
    while i < j and not word[i].isalnum():
        i += 1
    while j > i and not word[j - 1].isalnum():
        j -= 1
    return word[i:j]


def key_sequence(word: str, layout: str = "qwerty") -> list[int] | None:
    """Slot ids (1..26) the finger passes for `word`; adjacent repeats collapsed.

    A swipe trace does not show whether a key was meant once or twice, so
    "Schifffahrt" and "Straße" become s-c-h-i-f-a-h-r-t and s-t-r-a-s-e.
    """
    f = fold(word)
    if not f:
        return None
    relabel = LAYOUT_RELABEL[layout]
    seq: list[int] = []
    for ch in f:
        s = SLOT_LETTERS.index(relabel.get(ch, ch)) + 1
        if not seq or seq[-1] != s:
            seq.append(s)
    return seq


def slots_to_letters(seq, layout: str = "qwerty") -> str:
    inv = {v: k for k, v in LAYOUT_RELABEL[layout].items()}
    return "".join(inv.get(SLOT_LETTERS[s - 1], SLOT_LETTERS[s - 1]) for s in seq)
