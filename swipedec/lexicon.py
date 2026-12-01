"""Word list as a trie over key sequences, plus CTC beam search restricted to it.

Optionally the search may also build compounds that are not in the word list:
after a known modifier form ("arbeits", "apotheken") it may start again at the
root and must end in a known head word.

This is the Python reference implementation; the on-phone version will be a
native port that has to reproduce these scores.
"""
from __future__ import annotations

from itertools import product

import numpy as np

from .layouts import N_CLASSES, key_sequence

NEG = -1e30


def compound_parts(parts_path, entries=(), open_heads=0):
    """(mods, heads) for Lexicon from the learned part table (scripts/build_compounds_de.py).
    open_heads: also allow the N most frequent lexicon words (4+ letters) as heads, scored by
    their unigram frequency, slightly raised (same rule as scripts/eval_context.py)."""
    import polars as pl
    parts = pl.read_parquet(parts_path)
    mods = dict(parts.filter(pl.col("kind") == "mod").select("form", "logp").iter_rows())
    heads = dict(parts.filter(pl.col("kind") == "head").select("form", "logp").iter_rows())
    seen = 0
    for w, lf in entries:
        if seen >= open_heads:
            break
        lw = w.lower()
        if len(lw) >= 4 and lw.isalpha():
            heads.setdefault(lw, lf + 2.0)
            seen += 1
    return mods, heads


class Lexicon:
    def __init__(self, entries, layout="qwerty", mods=None, heads=None):
        """entries: iterable of (word, log_frequency). Words sharing a key
        sequence (schon/schön, to/too) end at the same trie node.
        mods / heads: optional dicts {lowercase form: log probability} of
        productive compound modifiers and heads."""
        children = [[-1] * N_CLASSES]
        node_key = [0]
        self.node_words: dict[int, list[tuple[str, float]]] = {}
        self.node_mods: dict[int, list[tuple[str, float]]] = {}
        self.words: dict[str, float] = {}

        def insert(seq):
            n = 0
            for k in seq:
                c = children[n][k]
                if c < 0:
                    c = len(children)
                    children[n][k] = c
                    children.append([-1] * N_CLASSES)
                    node_key.append(k)
                n = c
            return n

        for w, lf in entries:
            if w in self.words:
                continue
            seq = key_sequence(w, layout)
            if not seq:
                continue
            self.node_words.setdefault(insert(seq), []).append((w, lf))
            self.words[w] = lf
        for m, lp in (mods or {}).items():
            seq = key_sequence(m, layout)
            if seq and len(seq) >= 2:
                self.node_mods.setdefault(insert(seq), []).append((m, lp))
        self.heads = heads or {}
        self.children = np.asarray(children, dtype=np.int32)
        self.node_key = np.asarray(node_key, dtype=np.int64)
        self.layout = layout
        self.n_nodes = len(children)
        self.mod_lp = np.full(self.n_nodes, NEG)
        for n, ms in self.node_mods.items():
            ms.sort(key=lambda x: -x[1])
            self.mod_lp[n] = ms[0][1]
        # where a second compound part may start after a part ending in key k:
        # any other key c from the root, or, if the part starts with k itself
        # (Schiff+fahrt: the doubled key is swiped once), its second key.
        root = self.children[0]
        self.jump_nodes, self.jump_keys = {}, {}
        for k in range(1, N_CLASSES):
            nodes, keys = [], []
            for c in range(1, N_CLASSES):
                if c == k:
                    continue
                if root[c] >= 0:
                    nodes.append(root[c]); keys.append(c)
                if root[k] >= 0 and self.children[root[k], c] >= 0:
                    nodes.append(self.children[root[k], c]); keys.append(c)
            self.jump_nodes[k] = np.asarray(nodes, dtype=np.int64)
            self.jump_keys[k] = np.asarray(keys, dtype=np.int64)

    def decode(self, logp, beam=100, compounds=False, compound_pen=0.0, prune_weight=0.5, max_parts=3, compound_beam=40,
               emit_prune=None):
        """logp [T, N_CLASSES] -> list of (word, ctc_log_prob, log_prior).

        Standard CTC prefix search where a prefix is a trie node (plus, for
        compounds, the modifiers already completed). Key sequences never repeat
        a key back to back, so a prefix can always be extended from both its
        blank and non-blank mass. Compound hypotheses get a beam of their own
        (pruned on ctc + prune_weight * prior): unlike a word they can continue
        with any key, so in a shared beam they would crowd real words out.

        emit_prune: extend a prefix by a key (or jump into a compound part with it) only in frames where that
        key's log probability is at least this; None searches everything. Most keys are near zero in any
        frame, so this saves most of the work (the app's search does the same: LexiconTrie.emitPrune).
        """
        NN = self.n_nodes
        nodes = np.zeros(1, dtype=np.int64)
        hist = np.zeros(1, dtype=np.int64)
        pb = np.zeros(1)
        pnb = np.full(1, NEG)
        h_prev, h_node, h_depth, h_prior, h_index = [0], [0], [0], [0.0], {}
        for t in range(logp.shape[0]):
            lp = logp[t]
            tot = np.logaddexp(pb, pnb)
            ch = self.children[nodes][:, 1:]
            bi, ki = np.nonzero(ch >= 0)
            if emit_prune is not None:
                ok = lp[ki + 1] >= emit_prune
                bi, ki = bi[ok], ki[ok]
            c_nodes = [nodes, ch[bi, ki]]
            c_hist = [hist, hist[bi]]
            c_pb = [tot + lp[0], np.full(len(bi), NEG)]
            c_pnb = [pnb + lp[self.node_key[nodes]], tot[bi] + lp[ki + 1]]
            if compounds:
                for s in np.nonzero(self.mod_lp[nodes] > -1e20)[0]:
                    h, n = int(hist[s]), int(nodes[s])
                    if h_depth[h] >= max_parts - 1:
                        continue
                    nh = h_index.get((h, n))
                    if nh is None:
                        nh = h_index[(h, n)] = len(h_prev)
                        h_prev.append(h); h_node.append(n); h_depth.append(h_depth[h] + 1)
                        h_prior.append(h_prior[h] + self.mod_lp[n] + compound_pen)
                    k = int(self.node_key[n])
                    jn = self.jump_nodes[k]
                    jk = self.jump_keys[k]
                    if emit_prune is not None:
                        ok = lp[jk] >= emit_prune
                        jn, jk = jn[ok], jk[ok]
                    c_nodes.append(jn)
                    c_hist.append(np.full(len(jn), nh, dtype=np.int64))
                    c_pb.append(np.full(len(jn), NEG))
                    c_pnb.append(tot[s] + lp[jk])
            c_nodes, c_hist = np.concatenate(c_nodes), np.concatenate(c_hist)
            state, inv = np.unique(c_hist * NN + c_nodes, return_inverse=True)
            pb = np.full(len(state), NEG)
            pnb = np.full(len(state), NEG)
            np.logaddexp.at(pb, inv, np.concatenate(c_pb))
            np.logaddexp.at(pnb, inv, np.concatenate(c_pnb))
            nodes, hist = state % NN, state // NN
            if len(state) > beam:
                score = np.logaddexp(pb, pnb)
                plain = np.nonzero(hist == 0)[0]
                if len(plain) > beam:
                    plain = plain[np.argpartition(-score[plain], beam)[:beam]]
                keep = plain
                if compounds:
                    comp = np.nonzero(hist > 0)[0]
                    if len(comp) > compound_beam:
                        cs = score[comp] + prune_weight * np.asarray(h_prior)[hist[comp]]
                        comp = comp[np.argpartition(-cs, compound_beam)[:compound_beam]]
                    keep = np.concatenate([plain, comp])
                nodes, hist, pb, pnb = nodes[keep], hist[keep], pb[keep], pnb[keep]
        tot = np.logaddexp(pb, pnb)
        out = []
        for n, h, s in zip(nodes.tolist(), hist.tolist(), tot.tolist()):
            if h == 0:
                for w, lf in self.node_words.get(n, ()):
                    out.append((w, s, lf))
                continue
            prior = h_prior[h]
            chain = []  # modifier forms, last one first; a node can hold two spellings (bruder/brüder)
            while h:
                chain.append([m for m, _ in self.node_mods[h_node[h]][:2]])
                h = h_prev[h]
            seen = set()
            for w, _ in self.node_words.get(n, ()):
                head = w.lower()
                hl = self.heads.get(head)
                if hl is None or head in seen:
                    continue
                seen.add(head)
                for combo in list(product(*reversed(chain)))[:4]:
                    out.append(("".join(combo) + head, s, prior + hl))
        return out
