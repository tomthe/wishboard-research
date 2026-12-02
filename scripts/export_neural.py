"""Export everything the on-phone decoder needs, plus a golden file to test the Kotlin port against.

Usage: python scripts/export_neural.py --out export/neural_v0

Writes
  encoder.onnx   xy [T,2] in key units, aspect [1]  ->  log-probabilities [T,27]
  lm.onnx        incremental step with cached keys/values (see LMStepExport)
  lexicon.bin    trie over key sequences (QWERTZ) with the cased words and their log frequency,
                 plus the compound modifiers and heads for building words missing from the list
  tokenizer.txt  BPE vocabulary and merges
  golden.json    real swipes from "data/own collection" with the reference pipeline's intermediate and final results
The ONNX models are checked against PyTorch, the Python BPE port (the algorithm the Kotlin code copies)
against the real tokenizer.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import deque
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from swipedec.layouts import clean_word, key_sequence  # noqa: E402
from swipedec.lexicon import Lexicon, compound_parts  # noqa: E402
from swipedec.lm import LM, WordScorer  # noqa: E402
from swipedec.model import Encoder, featurize  # noqa: E402
from prep_own import Geometry, resample  # noqa: E402

# decoder settings baked into the prototype (see runs/latency_limits)
BEAM, SHORTLIST, MAX_CONTEXT, LM_WEIGHT, SHORTLIST_FREQ_WEIGHT = 150, 24, 16, 0.8, 0.6
VOCAB_SIZE, LAYOUT = 300_000, "qwertz"
# compound search (runs/comp2): part table, open heads, own beam, penalty on the final score of built words
PARTS, OPEN_HEADS, COMPOUND_BEAM, NOVEL_PEN = "data/lex/de_parts_t4.parquet", 100_000, 200, 4.0


class EncoderExport(nn.Module):
    """featurize + Encoder for one swipe, written without in-place ops."""

    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.register_buffer("centre", torch.tensor([5.0, 1.5]))

    def forward(self, xy, aspect):
        xy = xy.unsqueeze(0)
        p = (xy - self.centre) / self.centre
        zero = torch.zeros_like(xy[:, :1])
        v = torch.cat([zero, xy[:, 1:] - xy[:, :-1]], 1)
        a = torch.cat([zero, v[:, 1:] - v[:, :-1]], 1)
        asp = torch.log(aspect.clamp(0.2, 5.0)).reshape(1, 1, 1).expand(1, xy.shape[1], 1)
        feats = torch.cat([p, v * 4.0, a * 8.0, asp], -1)
        h = self.enc.conv(feats.transpose(1, 2)).transpose(1, 2)
        h, _ = self.enc.gru(h)
        return F.log_softmax(self.enc.out(h), -1)[0]


class LMStepExport(nn.Module):
    """The language model as an incremental step: new tokens attend to cached keys/values of earlier ones.

    On the phone the text before the cursor is run once (past empty) and its keys/values are reused for
    every candidate word, instead of re-reading the context once per candidate.
    ids [B, L]; past_k, past_v [layers, heads, P, head_dim] (shared by the batch, P may be 0)
    -> next_lp [B, L]: log P(ids[:, j+1] | ...) (last column is meaningless), end_lp [B, L]: log P(a word ends
       after position j), k, v [layers, B, heads, L, head_dim] of the new tokens,
       last_lp [B, V]: log P(next token | everything up to the last position) for every token; the phone
       predicts the next word from it (scripts/add_next_token_output.py adds it to older bundles).
    """

    def __init__(self, lm, end_mask):
        super().__init__()
        self.lm = lm
        self.register_buffer("end_bias", torch.where(end_mask, 0.0, -1e30))

    def forward(self, ids, past_k, past_v):
        lm = self.lm
        B, L = ids.shape[0], ids.shape[1]
        P = past_k.shape[2]
        x = lm.tok(ids) + lm.pos(torch.arange(L, device=ids.device) + P)
        causal = torch.tril(torch.ones(L, L, device=ids.device)) > 0
        mask = torch.cat([torch.ones(L, P, device=ids.device) > 0, causal], 1)
        ks, vs = [], []
        for i, blk in enumerate(lm.blocks):
            D = x.shape[-1]
            qkv = blk.qkv(blk.ln1(x)).view(B, L, 3, blk.heads, D // blk.heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            k_all = torch.cat([past_k[i].unsqueeze(0).expand(B, -1, -1, -1), k], 2)
            v_all = torch.cat([past_v[i].unsqueeze(0).expand(B, -1, -1, -1), v], 2)
            a = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
            x = x + blk.proj(a.transpose(1, 2).reshape(B, L, D))
            x = x + blk.mlp(blk.ln2(x))
            ks.append(k)
            vs.append(v)
        logp = F.log_softmax(lm.head(lm.ln(x)), -1)
        next_lp = logp.gather(2, torch.roll(ids, -1, 1).unsqueeze(-1)).squeeze(-1)
        end_lp = torch.logsumexp(logp + self.end_bias, -1)
        return next_lp, end_lp, torch.stack(ks), torch.stack(vs), logp[:, -1]


def shrink_onnx(path, min_elems=50_000):
    """Make the model file smaller without changing what it computes at run time.

    1. A weight table that is stored a second time transposed (the language model's output layer is its
       embedding table) is replaced by a Transpose of the first copy.
    2. Large float32 tables are stored as float16 and cast back to float32 inside the graph. ONNX Runtime
       evaluates both once when the session is created, so inference speed is unchanged; the weights are
       rounded to 16-bit precision.
    """
    import onnx
    from onnx import helper, numpy_helper, TensorProto

    m = onnx.load(str(path))
    g = m.graph
    arrs = {i.name: numpy_helper.to_array(i) for i in g.initializer if i.data_type == TensorProto.FLOAT}
    big2d = [n for n, a in arrs.items() if a.ndim == 2 and a.size >= min_elems]
    new_nodes, drop = [], set()
    for a in big2d:
        for b in big2d:
            if a < b and a not in drop and b not in drop and arrs[a].shape == arrs[b].shape[::-1] and np.array_equal(arrs[a], arrs[b].T):
                new_nodes.append(helper.make_node("Transpose", [a], [b], perm=[1, 0], name=f"dedupe_{len(new_nodes)}"))
                drop.add(b)
    casts = []
    for init in list(g.initializer):
        if init.name in drop:
            g.initializer.remove(init)
        elif init.name in arrs and arrs[init.name].size >= min_elems:
            half = numpy_helper.from_array(arrs[init.name].astype(np.float16), init.name + "__f16")
            g.initializer.remove(init)
            g.initializer.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=f"f16_{len(casts)}"))
    old = list(g.node)
    del g.node[:]
    g.node.extend(casts + new_nodes + old)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))
    return len(drop), len(casts)


# ------------------------------------------------------------------ BPE reference port (what the Kotlin code implements)

def is_punct(ch: str) -> bool:
    import unicodedata
    o = ord(ch)
    return (33 <= o <= 47) or (58 <= o <= 64) or (91 <= o <= 96) or (123 <= o <= 126) or unicodedata.category(ch).startswith("P")


class BpePort:
    def __init__(self, vocab: dict, merges: list):
        self.vocab = vocab
        self.rank = {(a, b): i for i, (a, b) in enumerate(merges)}
        self.unk = vocab["<unk>"]
        self.cache = {}

    def pre_tokenize(self, text: str):
        """Metaspace (prepend always, split at spaces) then isolate punctuation."""
        t = text.replace(" ", "▁")
        if not t.startswith("▁"):
            t = "▁" + t
        pieces, cur = [], ""
        for ch in t:
            if ch == "▁":
                if cur:
                    pieces.append(cur)
                cur = "▁"
            elif is_punct(ch):
                if cur:
                    pieces.append(cur)
                pieces.append(ch)
                cur = ""
            else:
                cur += ch
        if cur:
            pieces.append(cur)
        return pieces

    def bpe(self, piece: str):
        ids = self.cache.get(piece)
        if ids is not None:
            return ids
        sym = list(piece)
        while len(sym) > 1:
            best, bi = None, -1
            for i in range(len(sym) - 1):
                r = self.rank.get((sym[i], sym[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            a, b = sym[bi], sym[bi + 1]
            out, i = [], 0
            while i < len(sym):
                if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(sym[i])
                    i += 1
            sym = out
        ids = [self.vocab.get(s, self.unk) for s in sym]
        self.cache[piece] = ids
        return ids

    def encode(self, text: str):
        if not text:
            return []
        return [i for piece in self.pre_tokenize(text) for i in self.bpe(piece)]


# ------------------------------------------------------------------ lexicon

def write_lexicon(entries, path, mods=None, heads=None):
    """Trie in breadth-first numbering: the children of node i are the nodes first_child[i] .. first_child[i+1]-1.

    With mods/heads (swipedec.lexicon.compound_parts) the file is version 2: the modifier forms are
    inserted into the same trie (as in swipedec.lexicon.Lexicon) and listed per node, and every word
    carries its log probability as a compound head (NaN: not a head)."""
    children = [dict()]
    node_words = {}

    def insert(seq):
        n = 0
        for k in seq:
            c = children[n].get(k)
            if c is None:
                c = len(children)
                children[n][k] = c
                children.append({})
            n = c
        return n

    for w, lf in entries:
        seq = key_sequence(w, LAYOUT)
        if not seq:
            continue
        node_words.setdefault(insert(seq), []).append((w, lf))
    node_mods = {}
    for m, lp in (mods or {}).items():
        seq = key_sequence(m, LAYOUT)
        if seq and len(seq) >= 2:
            node_mods.setdefault(insert(seq), []).append((m, lp))
    order, new_id, first_child = [0], {0: 0}, []
    q = deque([0])
    keys = [0]
    while q:
        n = q.popleft()
        first_child.append(len(order))
        for k in sorted(children[n]):
            c = children[n][k]
            new_id[c] = len(order)
            order.append(c)
            keys.append(k)
            q.append(c)
    first_child.append(len(order))
    words = sorted(((new_id[n], w, lf) for n, ws in node_words.items() for w, lf in ws), key=lambda x: (x[0], -x[2]))
    blob = bytearray()
    offs = [0]
    for _, w, _ in words:
        blob += w.encode("utf-8")
        offs.append(len(blob))
    n_nodes, n_words = len(order), len(words)
    if mods is None:
        with open(path, "wb") as f:
            f.write(struct.pack("<4sIII", b"SWLX", 1, n_nodes, n_words))
            f.write(np.asarray(keys, dtype=np.int8).tobytes())
            f.write(b"\0" * ((4 - n_nodes % 4) % 4))
            f.write(np.asarray(first_child, dtype="<i4").tobytes())
            f.write(np.asarray([w[0] for w in words], dtype="<i4").tobytes())
            f.write(np.asarray([w[2] for w in words], dtype="<f4").tobytes())
            f.write(np.asarray(offs, dtype="<i4").tobytes())
            f.write(bytes(blob))
        return n_nodes, n_words
    head_lp = [heads.get(w.lower(), float("nan")) for _, w, _ in words]
    mod_list = sorted(((new_id[n], m, lp) for n, ms in node_mods.items() for m, lp in ms), key=lambda x: (x[0], -x[2]))
    mblob = bytearray()
    moffs = [0]
    for _, m, _ in mod_list:
        mblob += m.encode("utf-8")
        moffs.append(len(mblob))
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIIII", b"SWLX", 2, n_nodes, n_words, len(mod_list)))
        f.write(np.asarray(keys, dtype=np.int8).tobytes())
        f.write(b"\0" * ((4 - n_nodes % 4) % 4))
        f.write(np.asarray(first_child, dtype="<i4").tobytes())
        f.write(np.asarray([w[0] for w in words], dtype="<i4").tobytes())
        f.write(np.asarray([w[2] for w in words], dtype="<f4").tobytes())
        f.write(np.asarray(offs, dtype="<i4").tobytes())
        f.write(np.asarray(head_lp, dtype="<f4").tobytes())
        f.write(np.asarray([m[0] for m in mod_list], dtype="<i4").tobytes())
        f.write(np.asarray([m[2] for m in mod_list], dtype="<f4").tobytes())
        f.write(np.asarray(moffs, dtype="<i4").tobytes())
        f.write(bytes(blob))
        f.write(bytes(mblob))
    return n_nodes, n_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="export/neural_v0")
    ap.add_argument("--enc", default="runs/enc_geo_synde/best.pt")
    ap.add_argument("--lm", default="runs/lm_de_v0/last.pt")
    ap.add_argument("--lm-data", default="data/lm/de")
    ap.add_argument("--lexicon", default="data/lex/de_lexicon.parquet")
    ap.add_argument("--own", default="data/own_collection")
    ap.add_argument("--n-golden", type=int, default=60)
    ap.add_argument("--shrink", action="store_true", help="smaller language-model file: no duplicate table, weights stored as float16 (see shrink_onnx)")
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE, help="most frequent lexicon words to ship")
    ap.add_argument("--parts", default=PARTS, help="compound part table; '' ships no compound search")
    ap.add_argument("--open-heads", type=int, default=OPEN_HEADS, help="also allow the N most frequent lexicon words as compound heads")
    ap.add_argument("--n-golden-compounds", type=int, default=40, help="simulated swipes of words missing from the lexicon, for the golden file")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    import onnxruntime as ort

    # ---------------- encoder
    ck = torch.load(ROOT / args.enc, map_location=cpu)
    enc = Encoder(ck["d"], ck["layers"]).eval()
    enc.load_state_dict(ck["model"])
    enc_x = EncoderExport(enc).eval()
    xy0 = torch.rand(37, 2) * torch.tensor([10.0, 3.0])
    torch.onnx.export(enc_x, (xy0, torch.tensor([0.78])), str(out / "encoder.onnx"), input_names=["xy", "aspect"],
                      output_names=["logp"], dynamic_axes={"xy": {0: "T"}, "logp": {0: "T"}}, opset_version=17, dynamo=False)
    # the encoder stays in float32: with float16 storage its recurrent layers drift (log-probabilities off by up to 0.6)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    enc_s = ort.InferenceSession(str(out / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
    worst = 0.0
    for T in (2, 3, 11, 48, 120, 256):
        xy = torch.rand(T, 2) * torch.tensor([10.0, 3.0])
        asp = torch.tensor([0.5 + T / 300])
        with torch.no_grad():
            ref = enc(featurize(xy[None], torch.ones(1, T, dtype=torch.bool), asp), torch.tensor([T]))[0].numpy()
        got = enc_s.run(None, {"xy": xy.numpy(), "aspect": asp.numpy()})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    print(f"encoder.onnx: {(out / 'encoder.onnx').stat().st_size / 1e6:.1f} MB, max |logp difference| vs PyTorch {worst:.2e}")

    # ---------------- language model
    tok = Tokenizer.from_file(str(ROOT / args.lm_data / "tokenizer.json"))
    lk = torch.load(ROOT / args.lm, map_location=cpu)
    lm = LM(lk["vocab"], lk["d"], lk["layers"], lk["heads"], lk["ctx"]).eval()
    lm.load_state_dict(lk["model"])
    scorer = WordScorer(lm, tok, cpu, max_context=MAX_CONTEXT)
    lm_x = LMStepExport(lm, scorer.end).eval()
    heads, hd, layers = lk["heads"], lk["d"] // lk["heads"], lk["layers"]
    torch.onnx.export(lm_x, (torch.randint(0, lk["vocab"], (3, 5)), torch.randn(layers, heads, 4, hd), torch.randn(layers, heads, 4, hd)),
                      str(out / "lm.onnx"), input_names=["ids", "past_k", "past_v"], output_names=["next_lp", "end_lp", "k", "v", "last_lp"],
                      dynamic_axes={"ids": {0: "B", 1: "L"}, "past_k": {2: "P"}, "past_v": {2: "P"}, "next_lp": {0: "B", 1: "L"},
                                    "end_lp": {0: "B", 1: "L"}, "k": {1: "B", 3: "L"}, "v": {1: "B", 3: "L"}, "last_lp": {0: "B"}},
                      opset_version=17, dynamo=False)
    if args.shrink:
        print("lm.onnx: removed %d duplicate tables, stored %d tables as float16" % shrink_onnx(out / "lm.onnx"))
    lm_s = ort.InferenceSession(str(out / "lm.onnx"), so, providers=["CPUExecutionProvider"])
    empty = np.zeros((layers, heads, 0, hd), dtype=np.float32)
    worst = 0.0
    for C, B, L in ((1, 1, 1), (2, 5, 3), (16, 48, 9), (7, 2, 40), (16, 30, 1)):
        ctx = torch.randint(0, lk["vocab"], (1, C))
        cand = torch.randint(0, lk["vocab"], (B, L))
        with torch.no_grad():                                   # reference: the plain model on context + candidate
            logp = F.log_softmax(lm(torch.cat([ctx.expand(B, -1), cand], 1)), -1)
        ref_tok = logp[:, C - 1: C - 1 + L].gather(2, cand.unsqueeze(-1)).squeeze(-1).numpy()
        ref_end = torch.logsumexp(logp[:, C - 1:] + lm_x.end_bias, -1).numpy()          # after 0..L candidate tokens
        # phone procedure: context except its last token once, then [last context token, candidate...] with the cache
        if C > 1:
            _, _, k, v, _ = lm_s.run(None, {"ids": ctx[:, :-1].numpy(), "past_k": empty, "past_v": empty})
            pk, pv = k[:, 0], v[:, 0]
        else:
            pk, pv = empty, empty
        seq = torch.cat([ctx[:, -1:].expand(B, -1), cand], 1).numpy()
        nxt, end, _, _, last = lm_s.run(None, {"ids": seq, "past_k": pk, "past_v": pv})
        worst = max(worst, float(np.abs(nxt[:, :L] - ref_tok).max()), float(np.abs(end - ref_end).max()),
                    float(np.abs(last - logp[:, -1].numpy()).max()))
    print(f"lm.onnx: {(out / 'lm.onnx').stat().st_size / 1e6:.1f} MB, max |log-prob difference| cached step vs plain PyTorch model {worst:.2e}")

    # ---------------- tokenizer
    tj = json.load(open(ROOT / args.lm_data / "tokenizer.json", encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in tj["model"]["merges"]]
    by_id = sorted(vocab, key=vocab.get)
    assert [vocab[t] for t in by_id] == list(range(len(by_id))) and all(" " not in t and "\n" not in t for t in by_id)
    with open(out / "tokenizer.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{len(by_id)} {len(merges)}\n")
        f.write("\n".join(by_id) + "\n")
        f.write("\n".join(f"{a} {b}" for a, b in merges) + "\n")
    port = BpePort(vocab, merges)

    # ---------------- lexicon
    lx = pl.read_parquet(ROOT / args.lexicon).select("word", "freq").sort("freq", descending=True).head(args.vocab_size)
    tot = lx["freq"].sum()
    entries = [(w, math.log(f / tot)) for w, f in zip(lx["word"].to_list(), lx["freq"].to_list())]
    mods = heads = None
    if args.parts:
        mods, heads = compound_parts(ROOT / args.parts, entries, args.open_heads)
    n_nodes, n_words = write_lexicon(entries, out / "lexicon.bin", mods, heads)
    print(f"lexicon.bin: {(out / 'lexicon.bin').stat().st_size / 1e6:.1f} MB, {n_words} words, {n_nodes} trie nodes"
          + (f", {len(mods)} compound modifiers, {len(heads)} heads" if mods else ""))
    lex = Lexicon(entries, LAYOUT, mods, heads)
    compounds = mods is not None

    def shortlist_of(logp):
        cands = lex.decode(logp, BEAM, compounds=compounds, compound_beam=COMPOUND_BEAM)
        cands.sort(key=lambda c: -(c[1] + SHORTLIST_FREQ_WEIGHT * c[2]))
        short = {}
        for w, ctc, lf in cands[:SHORTLIST]:
            short.setdefault(w, ctc)
            short.setdefault(w[:1].upper() + w[1:], ctc)
        return short

    def final_score(w, ctc, lm_s):
        novel = w not in lex.words and (w[:1].lower() + w[1:]) not in lex.words
        return ctc + LM_WEIGHT * lm_s - (NOVEL_PEN if compounds and novel else 0.0)

    # BPE port vs the real tokenizer, on every lexicon word and on real sentences
    probes = [w for w, _ in entries]
    with open(ROOT / "data" / "text" / "de" / "tatoeba.txt", encoding="utf-8") as f:
        probes += [line.rstrip("\n") for _, line in zip(range(20000), f)]
    probes += ["", " ", "a  b", "Hallo, Welt!", "geht's", "E-Mail-Adresse", "100 % sicher (wirklich).", "Preis: 5€ + 3 $", "naïve café 😀 ok", "ß", "Über-Ich"]
    bad = [p for p in probes if port.encode(p) != tok.encode(p).ids]
    print(f"BPE port vs tokenizers library: {len(bad)} mismatches in {len(probes)} strings" + (f", e.g. {bad[:5]}" if bad else ""))

    # ---------------- golden file from the user's real swipes
    recs = []
    for fpath in sorted((ROOT / args.own).glob("swipes-*.jsonl")):
        recs += [json.loads(line) for line in open(fpath, encoding="utf-8") if line.strip()]
    layouts = {r["layout_id"]: r for r in recs if r["type"] == "layout"}
    swipes = [r for r in recs if r["type"] == "swipe"]
    pick = [swipes[i] for i in np.linspace(0, len(swipes) - 1, min(args.n_golden, len(swipes))).round().astype(int)]
    cases = []
    for r in pick:
        lay = layouts[r["layout_id"]]
        g = Geometry(lay)
        pts = np.asarray(r["points"], dtype=np.float64)
        xk, yk = g.to_units(pts[:, 0], pts[:, 1])
        xy, _ = resample(pts[:, 2], xk, yk)
        with torch.no_grad():
            logp = enc(featurize(torch.from_numpy(xy)[None], torch.ones(1, len(xy), dtype=torch.bool), torch.tensor([g.aspect], dtype=torch.float32)),
                       torch.tensor([len(xy)]))[0].numpy().astype(np.float64)
        short = shortlist_of(logp)
        ws = list(short)
        context = " ".join(r["sentence"].split()[: r["word_idx"]])
        lms = scorer.score(context, ws)
        ranked = sorted(((w, short[w], s, final_score(w, short[w], s)) for w, s in zip(ws, lms)), key=lambda x: -x[3])
        cases.append({
            "target": clean_word(r["target"]), "context": context,
            "keys": [{"label": k["label"], "x": k["vx"], "y": k["vy"], "w": k["vw"], "h": k["vh"]}
                     for k in lay["keys"] if len(k["label"]) == 1 and k["label"].isalpha()],
            "points": r["points"],
            "xy": [[round(float(a), 5), round(float(b), 5)] for a, b in xy], "aspect": g.aspect,
            "context_ids": ([0] + (tok.encode(context).ids if context.strip() else []))[-MAX_CONTEXT:],
            "n_shortlist": len(ws),
            "top": [{"word": w, "ctc": c, "lm": s, "score": t} for w, c, s, t in ranked[:5]],
        })
    # simulated swipes of words that are not in the lexicon (most need the compound search), given as traces
    comp_cases = []
    sim = ROOT / "data" / "proc" / "sim543_oov"
    if compounds and args.n_golden_compounds and sim.with_suffix(".npz").exists():
        z = np.load(sim.with_suffix(".npz"))
        sxy, soff, sasp = z["xy"], z["offsets"], z["aspect"]
        meta = pl.read_parquet(sim.with_suffix(".parquet"))
        rows = np.nonzero(meta["formable"].to_numpy())[0]
        rows = rows[np.linspace(0, len(rows) - 1, min(args.n_golden_compounds, len(rows))).round().astype(int)]
        for i in rows.tolist():
            xy = sxy[soff[i]: soff[i + 1]].astype(np.float32)
            asp = float(sasp[i])
            with torch.no_grad():
                logp = enc(featurize(torch.from_numpy(xy)[None], torch.ones(1, len(xy), dtype=torch.bool), torch.tensor([asp], dtype=torch.float32)),
                           torch.tensor([len(xy)]))[0].numpy().astype(np.float64)
            short = shortlist_of(logp)
            ws = list(short)
            context = " ".join(meta["sentence"][i].split()[: meta["word_idx"][i]])
            lms = scorer.score(context, ws)
            ranked = sorted(((w, short[w], s, final_score(w, short[w], s)) for w, s in zip(ws, lms)), key=lambda x: -x[3])
            comp_cases.append({
                "target": meta["word"][i], "context": context,
                "xy": [[float(a), float(b)] for a, b in xy], "aspect": asp,
                "context_ids": ([0] + (tok.encode(context).ids if context.strip() else []))[-MAX_CONTEXT:],
                "n_shortlist": len(ws),
                "top": [{"word": w, "ctc": c, "lm": s, "score": t} for w, c, s, t in ranked[:5]],
            })
        hit_c = sum(c["top"][0]["word"] == c["target"] for c in comp_cases)
        print(f"golden.json: {len(comp_cases)} simulated swipes of words missing from the lexicon (reference top-1 correct on {hit_c})")
    tok_cases = [{"text": t, "ids": tok.encode(t).ids} for t in
                 sorted({c["context"] for c in cases + comp_cases} | {t["word"] for c in cases + comp_cases for t in c["top"]})
                 + probes[-11:] + [w for w, _ in entries[:: len(entries) // 1500]]]
    key_cases = [{"word": w, "seq": key_sequence(w, LAYOUT)} for w in
                 ["Straße", "Schifffahrt", "für", "Ärger", "Yacht", "zwölf", "geht's", "E-Mail", "aa", "Öl", "café", "x1"]
                 + [w for w, _ in entries[:: len(entries) // 300]]]
    golden = {"settings": {"beam": BEAM, "shortlist": SHORTLIST, "max_context": MAX_CONTEXT, "lm_weight": LM_WEIGHT,
                           "shortlist_freq_weight": SHORTLIST_FREQ_WEIGHT,
                           "compound_beam": COMPOUND_BEAM, "novel_penalty": NOVEL_PEN if compounds else 0.0},
              "swipes": cases, "trace_swipes": comp_cases, "tokenizer": tok_cases, "key_sequences": key_cases}
    json.dump(golden, open(out / "golden.json", "w", encoding="utf-8"), ensure_ascii=False)
    hit = sum(c["top"][0]["word"] == c["target"] for c in cases)
    print(f"golden.json: {len(cases)} swipes (reference top-1 correct on {hit}), {len(tok_cases)} tokenizer cases, {len(key_cases)} key-sequence cases")


if __name__ == "__main__":
    main()
