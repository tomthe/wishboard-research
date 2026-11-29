"""Trace simulator v3: a generative model (flow matching) that draws a swipe for a key sequence.

The model sees only geometry (key centres along the word), never letters, so it
can draw words of any language on this keyboard. A swipe is represented as M
points evenly spaced in time. Generation starts from the straight polyline
through the key centres plus noise and is transported to a realistic trace in a
few integration steps; the noise is what makes every sample a different "hand".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

M_POINTS = 128
CENTRE = (5.0, 1.5)
NOISE_STD = 0.5  # key widths


def fourier(x, n=8):
    """[..., 1] in [0, 1] -> [..., 2n] sin/cos features."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    a = x * f
    return torch.cat([a.sin(), a.cos()], -1)


def resample_time(xy, lengths, m=M_POINTS):
    """Padded [B, T, 2] traces -> [B, m, 2], m points evenly spaced in time."""
    B = xy.shape[0]
    pos = torch.linspace(0, 1, m, device=xy.device)[None, :] * (lengths[:, None] - 1).clamp(min=0)
    lo = pos.floor().long()
    hi = torch.minimum(lo + 1, (lengths[:, None] - 1).clamp(min=0))
    w = (pos - lo)[..., None]
    g = lambda i: xy.gather(1, i[..., None].expand(B, m, 2))
    return g(lo) * (1 - w) + g(hi) * w


def skeleton(centres, key_mask, m=M_POINTS):
    """Polyline through the key centres, m points evenly spaced along its length.

    centres [B, K, 2] (padded), key_mask [B, K] True for real keys.
    Returns points [B, m, 2], arc position of every key in [0, 1] [B, K], total length [B].
    """
    B, K, _ = centres.shape
    n = key_mask.sum(1)
    last = centres.gather(1, (n - 1).clamp(min=0)[:, None, None].expand(B, 1, 2))
    c = torch.where(key_mask[..., None], centres, last)            # pad by repeating the last key
    seg = (c[:, 1:] - c[:, :-1]).norm(dim=-1)                      # [B, K-1]
    cum = torch.cat([torch.zeros(B, 1, device=c.device), seg.cumsum(1)], 1)
    total = cum[:, -1]
    u = torch.linspace(0, 1, m, device=c.device)[None, :] * total[:, None]
    i = torch.searchsorted(cum.contiguous(), u.contiguous(), right=True).clamp(1, K - 1)
    c0 = c.gather(1, (i - 1)[..., None].expand(B, m, 2))
    c1 = c.gather(1, i[..., None].expand(B, m, 2))
    s0 = cum.gather(1, i - 1)
    d = (cum.gather(1, i) - s0).clamp(min=1e-6)
    w = ((u - s0) / d).clamp(0, 1)[..., None]
    pts = c0 * (1 - w) + c1 * w
    arc = cum / total.clamp(min=1e-6)[:, None]
    return pts, arc, total


class FlowGen(nn.Module):
    def __init__(self, d=256, layers=6, heads=4, m=M_POINTS):
        super().__init__()
        self.m = m
        self.traj_in = nn.Linear(2 + 2 + 16, d)        # noisy point, skeleton point, position in time
        self.key_in = nn.Linear(2 + 16 + 2, d)         # key centre, position along the word, first/last flags
        self.cond = nn.Sequential(nn.Linear(16 + 3, d), nn.GELU(), nn.Linear(d, d))
        self.kind = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, base, tau, centres, key_mask, arc, total, log_frames):
        """Velocity of the residual at flow time tau. x, base [B, M, 2] (centred), tau [B]."""
        B, M, _ = x.shape
        K = centres.shape[1]
        n = key_mask.sum(1)
        tpos = torch.linspace(0, 1, M, device=x.device)[None, :, None].expand(B, M, 1)
        h_traj = self.traj_in(torch.cat([x, base, fourier(tpos)], -1)) + self.kind.weight[0]
        idx = torch.arange(K, device=x.device)[None, :]
        flags = torch.stack([(idx == 0).expand(B, K), idx == (n[:, None] - 1)], -1).float()
        h_key = self.key_in(torch.cat([centres, fourier(arc[..., None]), flags], -1)) + self.kind.weight[1]
        cond = self.cond(torch.cat([fourier(tau[:, None]), log_frames[:, None] / 5.0, total[:, None] / 20.0, n[:, None].float() / 20.0], -1))
        h = torch.cat([h_key, h_traj], 1) + cond[:, None, :]
        pad = torch.cat([~key_mask, torch.zeros(B, M, dtype=torch.bool, device=x.device)], 1)
        h = self.enc(h, src_key_padding_mask=pad)
        return self.out(self.ln(h[:, K:]))


def prepare(xy, lengths, targets, target_lengths, slot_centres_t):
    """Real batch -> (x1 residual target pieces). Everything centred on the keyboard middle."""
    c0 = torch.tensor(CENTRE, device=xy.device)
    Kmax = max(2, int(target_lengths.max()))
    key_mask = torch.arange(Kmax, device=xy.device)[None, :] < target_lengths[:, None]
    centres = (slot_centres_t[targets[:, :Kmax]] - c0) * key_mask[..., None]
    x1 = resample_time(xy, lengths) - c0
    base, arc, total = skeleton(centres, key_mask)
    return x1, base, centres, key_mask, arc, total


@torch.no_grad()
def sample(model, centres, key_mask, log_frames, steps=24):
    """Draw traces for key-centre sequences (centred). Returns [B, M, 2] centred points."""
    base, arc, total = skeleton(centres, key_mask)
    r = NOISE_STD * torch.randn_like(base)
    B = base.shape[0]
    for s in range(steps):
        tau = torch.full((B,), s / steps, device=base.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(base + r, base, tau, centres, key_mask, arc, total, log_frames)
        r = r + v.float() / steps
    return base + r
