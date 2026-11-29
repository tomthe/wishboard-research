"""Small causal transformer language model over subword tokens, and word scoring."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NL = 0  # <nl>: line / sentence separator


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    def __init__(self, vocab, d=256, layers=4, heads=4, ctx=64):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


class WordScorer:
    """log P(word | text before it), including that the word ends there."""

    def __init__(self, model, tokenizer, device, max_context=40):
        self.model, self.tok, self.device, self.max_context = model.eval(), tokenizer, device, max_context
        vocab = tokenizer.get_vocab()
        end = torch.zeros(len(vocab), dtype=torch.bool)
        for s, i in vocab.items():
            # after a finished word comes a new word, a line break or punctuation (not a hyphen or apostrophe, which continue it)
            if s.startswith("▁") or s == "<nl>" or (len(s) == 1 and not s.isalnum() and s not in "-'"):
                end[i] = True
        self.end = end.to(device)

    @torch.no_grad()
    def score(self, context: str, words: list[str]) -> list[float]:
        ctx = [NL] + (self.tok.encode(context).ids if context.strip() else [])
        ctx = ctx[-self.max_context:]
        cands = [self.tok.encode(w).ids for w in words]
        room = self.model.ctx - len(ctx)
        L = min(max(len(c) for c in cands), room)
        ids = torch.zeros(len(cands), len(ctx) + L, dtype=torch.long)
        n = torch.zeros(len(cands), dtype=torch.long)
        for i, c in enumerate(cands):
            c = c[:L]
            ids[i, : len(ctx)] = torch.tensor(ctx)
            ids[i, len(ctx): len(ctx) + len(c)] = torch.tensor(c)
            n[i] = len(c)
        ids, n = ids.to(self.device), n.to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(ids)
        logp = F.log_softmax(logits.float(), -1)
        p0 = len(ctx) - 1                                   # position that predicts the first word token
        tgt = ids[:, len(ctx):]                             # [B, L]
        tok_lp = logp[:, p0: p0 + L].gather(2, tgt[..., None]).squeeze(-1)
        tok_lp = tok_lp.masked_fill(torch.arange(L, device=self.device)[None, :] >= n[:, None], 0.0)
        last = logp[torch.arange(len(cands), device=self.device), p0 + n]   # distribution after the word's last token
        end_lp = torch.logsumexp(last.masked_fill(~self.end, -1e30), -1)
        return (tok_lp.sum(1) + end_lp).tolist()
