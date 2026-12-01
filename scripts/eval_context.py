"""Sentence-level evaluation: encoder + lexicon search + context language model, capitalisation scored.

Usage: python scripts/eval_context.py --ckpt runs/enc_geo_synde/best.pt --lm runs/lm_de_v0/last.pt --lm-data data/lm/de \
           --data data/proc/s5_de --lexicon data/lex/de_lexicon.parquet --layout qwertz,qwerty
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.layouts import key_sequence  # noqa: E402
from swipedec.lexicon import Lexicon  # noqa: E402
from swipedec.lm import LM, WordScorer  # noqa: E402
from swipedec.model import Encoder, SwipeSet, featurize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lm", required=True)
    ap.add_argument("--lm-data", required=True, help="directory with tokenizer.json")
    ap.add_argument("--data", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--layout", default="qwertz,qwerty")
    ap.add_argument("--vocab-size", type=int, default=300000)
    ap.add_argument("--beam", type=int, default=100)
    ap.add_argument("--shortlist", type=int, default=60, help="candidates passed to the language model")
    ap.add_argument("--max-context", type=int, default=40, help="language-model context length in tokens")
    ap.add_argument("--parts", default=None, help="compound parts parquet: lets the search build compounds missing from the lexicon")
    ap.add_argument("--compound-pen", type=float, default=0.0, help="added to the log prior per compound joint")
    ap.add_argument("--open-heads", type=int, default=0, help="also allow the N most frequent lexicon words (4+ letters) as compound heads")
    ap.add_argument("--prune-weight", type=float, default=0.5)
    ap.add_argument("--compound-beam", type=int, default=40)
    ap.add_argument("--emit-prune", type=float, default=None, help="search: extend by a key only in frames where its log probability is at least this (the app's LexiconTrie.emitPrune)")
    ap.add_argument("--novel-pen", type=float, default=0.0, help="subtracted from the final score of words that are not in the lexicon (built compounds)")
    ap.add_argument("--compound-shortlist", type=int, default=0, help="also pass the N best built compounds to the language model, beyond --shortlist")
    ap.add_argument("--weights", default=None, help="'LM,freq[,freq_nocontext]': use these fixed weights and score every swipe instead of tuning on half")
    ap.add_argument("--fold-ckpts", default=None, help="directory from finetune_cv.py (fold{k}.pt, folds.npy): every swipe is read by the encoder that was not tuned on its session")
    ap.add_argument("--dump-errors", default=None, help="write every with-context error with the scores of target and winner to this file")
    ap.add_argument("--only", default=None, help="'formable' / 'unformable': restrict to that subset (simulated sets)")
    ap.add_argument("--ens-fold-ckpts", default="", help="comma-separated further fold-checkpoint directories (same folds.npy): average the encoders' probabilities")
    ap.add_argument("--ens-ckpts", default="", help="comma-separated further checkpoints whose probabilities are averaged in (no folds)")
    ap.add_argument("--ens-mode", default="word", help="'word': the first encoder searches, the others re-score its shortlist (mean CTC log-prob); 'frame': average per frame (fails: CTC spikes differ in timing)")
    ap.add_argument("--save-feats", default=None, help="pickle the per-swipe candidate scores here (for scripts/sweep_lmweight.py)")
    args = ap.parse_args()
    from swipedec.gpuwait import wait_for_gpu
    wait_for_gpu(3)   # other jobs share the card

    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location=dev)
    enc = Encoder(ck["d"], ck["layers"]).to(dev).eval()
    enc.load_state_dict(ck["model"])
    lk = torch.load(args.lm, map_location=dev)
    lm = LM(lk["vocab"], lk["d"], lk["layers"], lk["heads"], lk["ctx"]).to(dev)
    lm.load_state_dict(lk["model"])
    scorer = WordScorer(lm, Tokenizer.from_file(str(Path(args.lm_data) / "tokenizer.json")), dev, max_context=args.max_context)

    ds = SwipeSet(args.data + ".npz", dev)
    meta = pl.read_parquet(args.data + ".parquet")
    layouts = args.layout.split(",")
    sel = meta["layout"].is_in(layouts).to_numpy()
    if args.only:
        sel &= meta["formable"].to_numpy() == (args.only == "formable")
    rows = np.nonzero(sel)[0]
    words = [w.replace("’", "'") for w in meta["word"].gather(rows).to_list()]
    row_layout = meta["layout"].gather(rows).to_list()
    sentences = meta["sentence"].gather(rows).to_list()
    widx = meta["word_idx"].gather(rows).to_list()
    contexts = [" ".join((s or "").split()[:i]) for s, i in zip(sentences, widx)]

    lx = pl.read_parquet(args.lexicon).select("word", "freq").sort("freq", descending=True).head(args.vocab_size)
    tot = lx["freq"].sum()
    entries = [(w, math.log(f / tot)) for w, f in zip(lx["word"].to_list(), lx["freq"].to_list())]
    mods = heads = None
    if args.parts:
        parts = pl.read_parquet(args.parts)
        mods = dict(parts.filter(pl.col("kind") == "mod").select("form", "logp").iter_rows())
        heads = dict(parts.filter(pl.col("kind") == "head").select("form", "logp").iter_rows())
    if heads is not None and args.open_heads:
        seen = 0
        for w, lf in entries:
            lw = w.lower()
            if len(lw) >= 4 and lw.isalpha():
                heads.setdefault(lw, lf + 2.0)   # backoff: unigram frequency, slightly raised
                seen += 1
                if seen >= args.open_heads:
                    break
    lexs = {lay: Lexicon(entries, lay, mods, heads) for lay in layouts}
    in_lex = lexs[layouts[0]].words
    compound_words = bool(args.parts)

    encs, row_fold = {0: enc}, np.zeros(len(rows), dtype=np.int64)
    if args.fold_ckpts:
        row_fold = np.load(Path(args.fold_ckpts) / "folds.npy")[rows]
        encs = {}
        for f in sorted(set(row_fold.tolist())):
            fk = torch.load(Path(args.fold_ckpts) / f"fold{f}.pt", map_location=dev)
            encs[f] = Encoder(fk["d"], fk["layers"]).to(dev).eval()
            encs[f].load_state_dict(fk["model"])
    def load_enc(path):
        k_ = torch.load(path, map_location=dev)
        e_ = Encoder(k_["d"], k_["layers"]).to(dev).eval()
        e_.load_state_dict(k_["model"])
        return e_

    def run_encs(encs):
        out_l = [None] * len(rows)
        with torch.no_grad():
            for f, e in encs.items():
                pos = np.nonzero(row_fold == f)[0]
                for i in range(0, len(pos), 128):
                    idx = torch.from_numpy(rows[pos[i:i + 128]]).to(dev)
                    xy, L, mask = ds.batch(idx)
                    out = e(featurize(xy, mask, ds.aspect[idx]), L).cpu().numpy()
                    for j, n in enumerate(L.cpu().numpy()):
                        out_l[pos[i + j]] = out[j, :n].astype(np.float64)
        return out_l

    members = [run_encs(encs)]
    for d_ in [x for x in args.ens_fold_ckpts.split(",") if x]:
        members.append(run_encs({f: load_enc(Path(d_) / f"fold{f}.pt") for f in encs}))
    for c_ in [x for x in args.ens_ckpts.split(",") if x]:
        members.append(run_encs({f: load_enc(c_) for f in encs}))
    if len(members) == 1 or args.ens_mode == "word":
        logps = members[0]
    else:   # average of the probabilities, per frame
        logps = [np.logaddexp.reduce(np.stack([m[k] for m in members]), axis=0) - np.log(len(members)) for k in range(len(rows))]

    feats = []  # per swipe: list of (word, ctc, log_freq, lm)
    with torch.no_grad():
        for _ in (0,):
            for k in range(len(rows)):
                cands = lexs[row_layout[k]].decode(logps[k], args.beam, compounds=bool(args.parts),
                                                   compound_pen=args.compound_pen, prune_weight=args.prune_weight,
                                                   compound_beam=args.compound_beam, emit_prune=args.emit_prune)
                cands.sort(key=lambda c: -(c[1] + 0.6 * c[2]))
                short = {}
                picked = cands[: args.shortlist]
                if args.compound_shortlist:
                    picked = picked + [c for c in cands[args.shortlist:] if c[0] not in in_lex][: args.compound_shortlist]
                if len(members) > 1 and args.ens_mode == "word" and picked:
                    import torch.nn.functional as F_
                    seqs = [key_sequence(w, row_layout[k]) or [1] for w, _, _ in picked]
                    tg = torch.tensor([c for q in seqs for c in q], dtype=torch.long)
                    tl_ = torch.tensor([len(q) for q in seqs], dtype=torch.long)
                    tot_ = np.array([c for _, c, _ in picked])
                    for m in members[1:]:
                        lp_ = torch.from_numpy(m[k]).float()
                        T_ = lp_.shape[0]
                        nll = F_.ctc_loss(lp_[:, None, :].expand(T_, len(seqs), lp_.shape[1]), tg,
                                          torch.full((len(seqs),), T_, dtype=torch.long), tl_, reduction="none")
                        tot_ = tot_ + np.maximum(-nll.numpy(), -1e4)
                    tot_ = tot_ / len(members)
                    picked = [(w, float(c), lf) for (w, _, lf), c in zip(picked, tot_)]
                for w, ctc, lf in picked:
                    short.setdefault(w, (ctc, lf))
                    cap = w[:1].upper() + w[1:]     # any word may have to be capitalised (sentence start)
                    short.setdefault(cap, (ctc, lf))
                ws = list(short)
                lms = scorer.score(contexts[k], ws) if ws else []
                feats.append([(w, short[w][0], short[w][1], s) for w, s in zip(ws, lms)])

    if args.save_feats:
        import pickle
        novel = [[w not in in_lex and (w[:1].lower() + w[1:]) not in in_lex for w, *_ in f] for f in feats]
        tgt_in = [w in in_lex or (w[:1].lower() + w[1:]) in in_lex for w in words]
        with open(args.save_feats, "wb") as fh:
            pickle.dump({"feats": feats, "novel": novel, "words": words, "widx": widx, "layout": row_layout,
                         "contexts": contexts, "target_in_lex": tgt_in, "n_frames": [len(x) for x in logps]}, fh)

    def rank(k, a, lam, rule=False):
        best = {}
        for w, ctc, lf, s in feats[k]:
            if rule:  # no language model: lexicon case, capitalised only at sentence start
                if w not in in_lex and not (compound_words and w.islower()):
                    continue
                if widx[k] == 0:
                    w = w[:1].upper() + w[1:]
            sc = ctc + a * s + lam * lf
            if args.novel_pen and w not in in_lex and (w[:1].lower() + w[1:]) not in in_lex:
                sc -= args.novel_pen
            if sc > best.get(w, -1e30):
                best[w] = sc
        order = sorted(best, key=lambda w: -best[w])
        r = order.index(words[k]) if words[k] in best else None
        return r, (order[0] if order else None)

    ev, od = list(range(0, len(rows), 2)), list(range(1, len(rows), 2))
    fixed_w = [float(x) for x in args.weights.split(",")] if args.weights else None
    if fixed_w:
        od = list(range(len(rows)))

    def report(name, grid, rule):
        if fixed_w:
            best = (0.0, fixed_w[2] if len(fixed_w) > 2 else 0.6) if rule else (fixed_w[0], fixed_w[1])
        else:
            best = max(grid, key=lambda g: np.mean([rank(k, g[0], g[1], rule)[0] == 0 for k in ev]))
        res = [rank(k, best[0], best[1], rule) for k in od]
        top1 = np.mean([r[0] == 0 for r in res])
        top3 = np.mean([r[0] is not None and r[0] < 3 for r in res])
        print(f"{name}: top-1 {top1:.4f}  top-3 {top3:.4f}   (LM weight {best[0]:.1f}, frequency weight {best[1]:.1f}; n={len(od)})")
        if args.dump_errors and not rule:
            with open(args.dump_errors, "w", encoding="utf-8") as fh:
                fh.write(" | ".join(["target", "winner", "target_ctc", "target_lm", "winner_ctc", "winner_lm", "context"]) + chr(10))
                for k, (r, win) in zip(od, res):
                    if r == 0:
                        continue
                    sc = {w: (ctc, lm_s) for w, ctc, lf, lm_s in feats[k]}
                    t, wn = sc.get(words[k]), sc.get(win)
                    fmt = lambda v: "- | -" if v is None else f"{v[0]:.2f} | {v[1]:.2f}"
                    fh.write(f"{words[k]} | {win} | {fmt(t)} | {fmt(wn)} | {contexts[k][-60:]}" + chr(10))
        cat, ex = Counter(), {}
        for k, (r, win) in zip(od, res):
            w = words[k]
            if r == 0:
                continue
            if w not in in_lex and (w[:1].lower() + w[1:]) not in in_lex:
                c = "target not in lexicon"
            elif win is not None and win.lower() == w.lower():
                c = "right word, wrong capitalisation"
            elif r is None:
                c = "target not among candidates"
            elif key_sequence(win, row_layout[k]) == key_sequence(w, row_layout[k]):
                c = "lost to a word with the identical key sequence"
            else:
                c = "lost to a different key sequence"
            cat[c] += 1
            ex.setdefault(c, []).append(f"{w}->{win}")
        for c, n in cat.most_common():
            print(f"  {n/len(od):.4f} of swipes: {c}; e.g. {', '.join(ex[c][:10])}")
        return res

    lam_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    print(f"{len(rows)} swipes; cased scoring")
    base = report("no context (frequency + capitalise at sentence start)", [(0.0, lam) for lam in lam_grid], True)
    ctx = report("with context language model", [(a, lam) for a in (0.2, 0.4, 0.6, 0.8, 1.0, 1.3) for lam in (0.0, 0.2, 0.4)], False)
    fixed = sum(1 for b, c in zip(base, ctx) if b[0] != 0 and c[0] == 0)
    broken = sum(1 for b, c in zip(base, ctx) if b[0] == 0 and c[0] != 0)
    print(f"context fixed {fixed} swipes and broke {broken} (of {len(od)})")


if __name__ == "__main__":
    main()
