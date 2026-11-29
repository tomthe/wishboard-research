"""Train the subword tokenizer and encode the cleaned German text as token ids.

Usage: python scripts/build_lm_data.py data/text/de data/lm/de [--vocab 16000]

Writes tokenizer.json, one uint16 .bin per source and meta.json.
Lines are separated by the special token <nl> (id 0). Every word starts with
"▁" and punctuation is always a token of its own, so word boundaries can be
read off the token sequence.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers



def make_tokenizer():
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always"),
        pre_tokenizers.Punctuation(behavior="isolated"),
    ])
    return tok


def sample_lines(path, every):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % every == 0:
                yield line.rstrip("\n")


_TOK = None
_CACHE: dict = {}


def _init(tok_path):
    global _TOK
    _TOK = Tokenizer.from_file(tok_path)


def encode_lines(lines):
    """Token ids for a batch of lines, each followed by <nl> (id 0).

    Words are split at spaces before anything else, so a line's encoding is the
    concatenation of its words' encodings; caching per word makes this fast.
    """
    out = []
    cache, tok = _CACHE, _TOK
    for line in lines:
        for w in line.split(" "):
            ids = cache.get(w)
            if ids is None:
                ids = cache[w] = tok.encode(w).ids if w else []
            out.extend(ids)
        out.append(0)
    return np.asarray(out, dtype=np.uint16).tobytes()


def line_batches(path, n=100_000):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            buf.append(line.rstrip("\n"))
            if len(buf) >= n:
                yield buf
                buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--vocab", type=int, default=16000)
    args = ap.parse_args()
    src, out = Path(args.text_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {p.stem: p for p in sorted(src.glob("*.txt"))}
    tok_path = out / "tokenizer.json"

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
    else:
        t0 = time.time()
        tok = make_tokenizer()
        trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=["<nl>", "<unk>"], min_frequency=2, show_progress=False)

        def sample():
            for name, p in files.items():
                yield from sample_lines(p, 30 if name == "subtitles" else 3)

        tok.train_from_iterator(sample(), trainer)
        tok.save(str(tok_path))
        print(f"tokenizer: {tok.get_vocab_size()} tokens, {time.time()-t0:.0f}s", flush=True)

    meta = {"vocab": tok.get_vocab_size(), "sources": {}}
    with Pool(40, initializer=_init, initargs=(str(tok_path),)) as pool:
        for name, p in files.items():
            t0 = time.time()
            n_tok = 0
            with open(out / f"{name}.bin", "wb") as g:
                for b in pool.imap(encode_lines, line_batches(p), chunksize=1):
                    g.write(b)
                    n_tok += len(b) // 2
            meta["sources"][name] = {"tokens": n_tok}
            print(f"{name}: {n_tok:,} tokens, {time.time()-t0:.0f}s", flush=True)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
