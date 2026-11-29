"""Trace encoder: touch points -> per-frame probabilities over key slots (CTC)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layouts import N_CLASSES, SLOT_LETTERS, key_centres

N_FEAT = 7


class SwipeSet:
    """One or more preprocessed splits held on one device (flat traces + offsets).

    `paths` is a path or a list of paths; a path may end in ":geo" to mark its
    swipes for geo_relabel augmentation (see `self.geo`).
    """

    def __init__(self, paths, device):
        if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__"):
            paths = [paths]
        xy, lengths, targets, tl, aspect, geo = [], [], [], [], [], []
        for p in paths:
            if isinstance(p, dict):   # arrays already in memory (see take_rows); optional key "geo"
                z, is_geo = p, bool(p.get("geo", False))
            else:
                p = str(p)
                is_geo = p.endswith(":geo")
                z = np.load(p[:-4] if is_geo else p)
            xy.append(z["xy"]); lengths.append(z["lengths"]); targets.append(z["targets"])
            tl.append(z["target_lengths"]); aspect.append(z["aspect"])
            geo.append(np.full(len(z["lengths"]), is_geo))
        lengths = np.concatenate(lengths)
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        self.xy = torch.from_numpy(np.concatenate(xy)).to(device)
        self.offsets = torch.from_numpy(offsets).to(device)
        self.lengths = torch.from_numpy(lengths).long().to(device)
        self.targets = torch.from_numpy(np.concatenate(targets)).long().to(device)
        self.target_lengths = torch.from_numpy(np.concatenate(tl)).long().to(device)
        self.aspect = torch.from_numpy(np.concatenate(aspect)).to(device)
        self.geo = torch.from_numpy(np.concatenate(geo)).to(device)
        self.n = len(lengths)
        self.device = device

    def batch(self, idx):
        """Padded [B, T, 2] traces in key units, lengths, and the padding mask."""
        L = self.lengths[idx]
        ar = torch.arange(int(L.max()), device=self.device)
        mask = ar[None, :] < L[:, None]
        pos = torch.where(mask, self.offsets[idx][:, None] + ar[None, :], 0)
        xy = self.xy[pos] * mask[..., None]
        return xy, L, mask


def take_rows(path, idx=None, max_n=0, rng=None, geo=False):
    """Load a preprocessed split and keep the swipes `idx` (or a random `max_n` of them) as a
    dict of arrays that SwipeSet accepts. Rows may repeat in `idx`."""
    z = np.load(path)
    lengths = z["lengths"].astype(np.int64)
    if idx is None:
        idx = np.arange(len(lengths))
        if max_n and max_n < len(idx):
            idx = np.sort((rng or np.random.default_rng(0)).choice(len(idx), max_n, replace=False))
    idx = np.asarray(idx, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    L = lengths[idx]
    starts = np.repeat(offsets[idx] - np.concatenate([[0], np.cumsum(L)[:-1]]), L)
    frames = starts + np.arange(int(L.sum()))
    return {"xy": z["xy"][frames], "lengths": L.astype(np.int32), "targets": z["targets"][idx],
            "target_lengths": z["target_lengths"][idx], "aspect": z["aspect"][idx], "geo": geo}


def _relabel_tables():
    """Slot permutations for mirroring the keyboard left-right and shifting it
    by whole keys. Row [m*5 + d + 2] is for mirror m in {0,1}, shift d in -2..2;
    0 marks a key that would fall off the keyboard."""
    centres = key_centres()
    at = {(round(x, 2), round(y, 2)): SLOT_LETTERS.index(ch) + 1 for ch, (x, y) in centres.items()}
    tab = torch.zeros(10, N_CLASSES, dtype=torch.long)
    for m in (0, 1):
        for d in range(-2, 3):
            for ch, (x, y) in centres.items():
                nx = (10.0 - x if m else x) + d
                tab[m * 5 + d + 2, SLOT_LETTERS.index(ch) + 1] = at.get((round(nx, 2), round(y, 2)), 0)
    return tab


_RELABEL = None


def geo_relabel(xy, mask, lengths, targets, target_lengths, enable=None, p_identity=0.2, p_reverse=0.25):
    """Turn real swipes of English words into real swipes of non-words.

    Mirroring the keyboard, shifting it by whole keys or playing the swipe
    backwards maps every key onto another key, so the trace stays a genuine
    finger movement while the letters become a different sequence. This stops
    the encoder from learning English spelling instead of geometry.
    """
    global _RELABEL
    if _RELABEL is None or _RELABEL.device != xy.device:
        _RELABEL = _relabel_tables().to(xy.device)
    B, dev = xy.shape[0], xy.device
    ident = torch.rand(B, device=dev) < p_identity
    if enable is not None:
        ident |= ~enable
    m = (torch.rand(B, device=dev) < 0.5) & ~ident
    d = torch.randint(-2, 3, (B,), device=dev).masked_fill(ident, 0)
    tpad = torch.arange(targets.shape[1], device=dev)[None, :] >= target_lengths[:, None]
    new_t = _RELABEL[m.long() * 5 + d + 2].gather(1, targets)
    ok = ((new_t > 0) | tpad).all(1)
    d = torch.where(ok, d, 0)
    new_t = _RELABEL[m.long() * 5 + d + 2].gather(1, targets).masked_fill(tpad, 0)
    x = torch.where(m[:, None], 10.0 - xy[..., 0], xy[..., 0]) + d[:, None]
    xy = torch.stack([x, xy[..., 1]], -1) * mask[..., None]
    rev = (torch.rand(B, device=dev) < p_reverse) & ~ident
    ar = torch.arange(xy.shape[1], device=dev)[None, :]
    tidx = torch.where(rev[:, None], (lengths[:, None] - 1 - ar).clamp(min=0), ar)
    xy = xy.gather(1, tidx[..., None].expand(-1, -1, 2)) * mask[..., None]
    au = torch.arange(targets.shape[1], device=dev)[None, :]
    uidx = torch.where(rev[:, None], (target_lengths[:, None] - 1 - au).clamp(min=0), au)
    new_t = new_t.gather(1, uidx).masked_fill(tpad, 0)
    return xy, new_t


def augment(xy, mask):
    """Small random affine per swipe: keyboards differ in size, offset and tilt."""
    B = xy.shape[0]
    dev = xy.device
    centre = torch.tensor([5.0, 1.5], device=dev)
    scale = 1.0 + 0.10 * (2 * torch.rand(B, 2, device=dev) - 1)
    off = 0.06 * (2 * torch.rand(B, 2, device=dev) - 1)
    A = torch.zeros(B, 2, 2, device=dev)
    A[:, 0, 0], A[:, 1, 1] = scale[:, 0], scale[:, 1]
    A[:, 0, 1], A[:, 1, 0] = off[:, 0], off[:, 1]
    shift = 0.12 * torch.randn(B, 1, 2, device=dev)
    out = torch.einsum("btj,bij->bti", xy - centre, A) + centre + shift
    return out * mask[..., None]


def trunc_ends(xy, mask, lengths, target_lengths, p_start=0.0, p_end=0.0, frac=0.15):
    """Cut a random part (up to `frac` of the frames) off the start and/or end of some swipes, label kept.
    Imitates swipes that start late or stop short of the last key, so the encoder does not read
    such a swipe confidently as the shorter word (eine -> ein, zum -> um)."""
    B, T, _ = xy.shape
    dev = xy.device
    Lf = lengths.float()
    cut_e = (torch.rand(B, device=dev) * frac * Lf).floor().long() * (torch.rand(B, device=dev) < p_end)
    cut_s = (torch.rand(B, device=dev) * frac * Lf).floor().long() * (torch.rand(B, device=dev) < p_start)
    ok = (lengths - cut_e - cut_s) >= target_lengths + 2
    cut_e, cut_s = cut_e * ok, cut_s * ok
    new_l = lengths - cut_e - cut_s
    ar = torch.arange(T, device=dev)[None, :]
    idx = (ar + cut_s[:, None]).clamp(max=T - 1)
    new_mask = ar < new_l[:, None]
    out = xy.gather(1, idx[..., None].expand(-1, -1, 2)) * new_mask[..., None]
    return out, new_mask, new_l


def featurize(xy, mask, aspect):
    """Position, velocity, acceleration and key aspect ratio per frame."""
    centre = torch.tensor([5.0, 1.5], device=xy.device)
    half = torch.tensor([5.0, 1.5], device=xy.device)
    p = (xy - centre) / half
    v = torch.zeros_like(xy)
    v[:, 1:] = xy[:, 1:] - xy[:, :-1]
    a = torch.zeros_like(xy)
    a[:, 1:] = v[:, 1:] - v[:, :-1]
    asp = torch.log(aspect.clamp(0.2, 5.0))[:, None, None].expand(-1, xy.shape[1], 1)
    return torch.cat([p, v * 4.0, a * 8.0, asp], dim=-1) * mask[..., None]


class Encoder(nn.Module):
    def __init__(self, d=192, layers=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(N_FEAT, d, 5, padding=2), nn.GELU(),
            nn.Conv1d(d, d, 5, padding=2), nn.GELU(),
        )
        self.gru = nn.GRU(d, d, layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * d, N_CLASSES)

    def forward(self, feats, lengths):
        """feats [B, T, N_FEAT] -> log-probabilities [B, T, N_CLASSES]."""
        T = feats.shape[1]
        h = self.conv(feats.transpose(1, 2)).transpose(1, 2)
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=T)
        return F.log_softmax(self.out(self.drop(h)).float(), dim=-1)


def greedy_decode(logp, lengths):
    """Best key per frame, repeats merged, blanks removed. Returns lists of slot ids."""
    am = logp.argmax(-1).cpu().numpy()
    out = []
    for row, n in zip(am, lengths.cpu().numpy()):
        row = row[:n]
        keep = np.ones(n, dtype=bool)
        keep[1:] = row[1:] != row[:-1]
        out.append(row[keep & (row != 0)].tolist())
    return out
