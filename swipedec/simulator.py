"""Trace simulator v1: stitch new swipes out of pieces of real ones.

Every real swipe is cut at the moments the finger passes its keys. A piece
("leg") is the movement from one key to the next, remembered together with
where the finger came from and where it went afterwards. A swipe for a new
word is assembled leg by leg from real legs that had the same geometry
(same key-to-key vector, same previous and next vector), so the motor noise,
corner cutting and speed profile are real even though the word was never
swiped.
"""
from __future__ import annotations

import numpy as np
import torch

from .layouts import SLOT_LETTERS, key_centres

REAL_T_MAX = 256   # real swipes longer than this were squeezed in time by preprocessing
SYNTH_T_MAX = 400  # long German compounds need more room
EDGE = 1199  # code for "no previous / no next key"


def slot_centres() -> np.ndarray:
    c = key_centres()
    out = np.zeros((len(SLOT_LETTERS) + 1, 2))
    for i, ch in enumerate(SLOT_LETTERS):
        out[i + 1] = c[ch]
    return out


def disp_code(d):
    """Encode a key-to-key vector (multiples of half a key in x, whole rows in y)."""
    dx2 = np.rint(np.asarray(d)[..., 0] * 2).astype(np.int64)
    dy = np.rint(np.asarray(d)[..., 1]).astype(np.int64)
    return (dx2 + 50) * 8 + (dy + 3)


def ctx_code(dp, dc, dn):
    return (dp * 1200 + dc) * 1200 + dn


@torch.no_grad()
def align(ds, centres_t, bs=4096):
    """For every swipe, the frame at which the finger is taken to pass each key.

    Monotone assignment minimising squared distance to the key centres, with
    the first key pinned to touch-down and the last to lift-off.
    Returns frames [N, L_MAX] (int, -1 padded) and mean aligned distance [N].
    """
    dev = ds.device
    N, Lcap = ds.n, ds.targets.shape[1]
    frames = torch.full((N, Lcap), -1, dtype=torch.long, device=dev)
    mdist = torch.zeros(N, device=dev)
    order = torch.argsort(ds.lengths)
    INF = 1e9
    for chunk in torch.split(order, bs):
        xy, L, mask = ds.batch(chunk)
        tl = ds.target_lengths[chunk]
        B, T = xy.shape[0], xy.shape[1]
        Lm = int(tl.max())
        cen = centres_t[ds.targets[chunk][:, :Lm]]                       # [B, Lm, 2]
        cost = ((xy[:, None, :, :] - cen[:, :, None, :]) ** 2).sum(-1)   # [B, Lm, T]
        cost = cost.masked_fill(~mask[:, None, :], INF)
        D = torch.full((B, T), INF, device=dev)
        D[:, 0] = cost[:, 0, 0]
        back = torch.zeros((B, Lm, T), dtype=torch.long, device=dev)
        for i in range(1, Lm):
            pm, arg = torch.cummin(D, dim=1)
            Dn = torch.full((B, T), INF, device=dev)
            Dn[:, 1:] = cost[:, i, 1:] + pm[:, :-1]
            back[:, i, 1:] = arg[:, :-1]
            live = (i < tl)[:, None]
            D = torch.where(live, Dn, D)
        t = L - 1
        ar = torch.arange(B, device=dev)
        fr = torch.full((B, Lm), -1, dtype=torch.long, device=dev)
        for i in range(Lm - 1, -1, -1):
            live = i < tl
            fr[:, i] = torch.where(live, t, fr[:, i])
            if i > 0:
                t = torch.where(live, back[ar, i, t], t)
        fr[:, 0] = torch.where(tl >= 1, torch.zeros_like(t), fr[:, 0])
        frames[chunk, :Lm] = fr
        valid = fr >= 0
        d = (xy.gather(1, fr.clamp(min=0)[..., None].expand(-1, -1, 2)) - cen).norm(dim=-1)
        mdist[chunk] = (d * valid).sum(1) / valid.sum(1).clamp(min=1)
    return frames.cpu().numpy(), mdist.cpu().numpy()


def build_library(ds, max_mean_dist=1.2):
    """Cut all usable swipes of a SwipeSet into legs. Returns a dict of arrays."""
    cen = slot_centres()
    frames, mdist = align(ds, torch.from_numpy(cen).float().to(ds.device))
    lengths = ds.lengths.cpu().numpy()
    tl = ds.target_lengths.cpu().numpy()
    targets = ds.targets.cpu().numpy()
    offsets = ds.offsets.cpu().numpy()
    xy = ds.xy.cpu().numpy()
    aspect = ds.aspect.cpu().numpy()

    # id per distinct key sequence, so a word can be excluded as its own donor
    _, word_id = np.unique(targets, axis=0, return_inverse=True)
    word_id = word_id.reshape(-1)

    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    path_len = cs[offsets[1:] - 1] - cs[offsets[:-1]]
    speed = path_len / np.maximum(lengths - 1, 1)                      # key units per frame
    style = np.stack([np.log(np.maximum(speed, 1e-3)), np.log(np.maximum(mdist, 1e-2))], 1).astype(np.float32)

    ok = (lengths < REAL_T_MAX) & (mdist <= max_mean_dist)
    multi = np.nonzero(ok & (tl >= 2))[0]
    L = tl[multi]
    n_legs = L - 1
    tr = np.repeat(multi, n_legs)                                       # trace of each leg
    pos = np.concatenate([np.arange(k) for k in n_legs])                # leg index within trace
    f0, f1 = frames[tr, pos], frames[tr, pos + 1]
    a, b = targets[tr, pos], targets[tr, pos + 1]
    has_prev, has_next = pos > 0, pos + 2 < tl[tr]
    prv = np.where(has_prev, targets[tr, np.maximum(pos - 1, 0)], 0)
    nxt = np.where(has_next, targets[tr, np.minimum(pos + 2, targets.shape[1] - 1)], 0)
    dc = disp_code(cen[b] - cen[a])
    dp = np.where(has_prev, disp_code(cen[a] - cen[prv]), EDGE)
    dn = np.where(has_next, disp_code(cen[nxt] - cen[b]), EDGE)
    single = np.nonzero(ok & (tl == 1))[0]
    return {
        "xy": xy, "leg_start": (offsets[tr] + f0).astype(np.int64), "leg_n": (f1 - f0).astype(np.int32),
        "leg_a": a.astype(np.int8), "leg_b": b.astype(np.int8), "leg_prev": prv.astype(np.int8), "leg_next": nxt.astype(np.int8),
        "leg_code": ctx_code(dp, dc, dn).astype(np.int64), "leg_dc": dc.astype(np.int32),
        "leg_word": word_id[tr].astype(np.int32), "leg_style": style[tr], "leg_aspect": aspect[tr],
        "tap_start": offsets[single].astype(np.int64), "tap_n": lengths[single].astype(np.int32),
        "tap_key": targets[single, 0].astype(np.int8), "tap_word": word_id[single].astype(np.int32),
        "tap_aspect": aspect[single],
        "n_traces": np.array([len(multi)]), "align_mean_dist": mdist.astype(np.float32),
        "trace_word": word_id.astype(np.int32), "trace_frames": frames.astype(np.int16),
    }


class LegLibrary:
    def __init__(self, path, word_parity=None):
        """word_parity 0/1: use only swipes of words with an even/odd id, so the
        simulator can be tested on words none of whose swipes it has seen."""
        z = np.load(path)
        for k in z.files:
            setattr(self, k, z[k])
        if word_parity is not None:
            keep = self.leg_word % 2 == word_parity
            for k in z.files:
                if k.startswith("leg_"):
                    setattr(self, k, getattr(self, k)[keep])
            keep = self.tap_word % 2 == word_parity
            for k in z.files:
                if k.startswith("tap_"):
                    setattr(self, k, getattr(self, k)[keep])
        self.cen = slot_centres()
        order = np.argsort(self.leg_code, kind="stable")
        codes, first = np.unique(self.leg_code[order], return_index=True)
        bounds = np.append(first, len(order))
        self._order = order
        self._exact = {int(c): (int(bounds[i]), int(bounds[i + 1])) for i, c in enumerate(codes)}
        # fallback groups: same key-to-key vector and same edge flags
        gkey = self.leg_dc.astype(np.int64) * 4 + (self.leg_prev > 0) * 2 + (self.leg_next > 0)
        gorder = np.argsort(gkey, kind="stable")
        gk, gfirst = np.unique(gkey[gorder], return_index=True)
        gb = np.append(gfirst, len(gorder))
        self._gorder = gorder
        self._group = {int(c): (int(gb[i]), int(gb[i + 1])) for i, c in enumerate(gk)}
        self._trees = {}
        self.stats = {"exact": 0, "near_context": 0, "near_vector": 0}

    def _context_feats(self, ids):
        a, b = self.cen[self.leg_a[ids]], self.cen[self.leg_b[ids]]
        p = np.where((self.leg_prev[ids] > 0)[:, None], a - self.cen[self.leg_prev[ids]], 0.0)
        n = np.where((self.leg_next[ids] > 0)[:, None], self.cen[self.leg_next[ids]] - b, 0.0)
        return np.concatenate([p, n], 1)

    def _candidates(self, c_prev, c_a, c_b, c_next, exclude_word):
        dc = int(disp_code(c_b - c_a))
        dp = int(disp_code(c_a - c_prev)) if c_prev is not None else EDGE
        dn = int(disp_code(c_next - c_b)) if c_next is not None else EDGE
        hit = self._exact.get(ctx_code(dp, dc, dn))
        if hit is not None:
            cand = self._order[hit[0]:hit[1]]
            if exclude_word >= 0:
                cand = cand[self.leg_word[cand] != exclude_word]
            if len(cand):
                self.stats["exact"] += 1
                return cand, False
        flags = (c_prev is not None) * 2 + (c_next is not None)
        g = self._group.get(dc * 4 + flags)
        kind = "near_context"
        if g is None:  # this key-to-key vector never occurs with these edge flags: nearest vector instead
            kind = "near_vector"
            best, bd = None, 1e9
            for key, rng_ in self._group.items():
                if key % 4 != flags:
                    continue
                i0 = self._gorder[rng_[0]]
                v = self.cen[self.leg_b[i0]] - self.cen[self.leg_a[i0]]
                d = float(((v - (c_b - c_a)) ** 2).sum())
                if d < bd:
                    best, bd = key, d
            g, gkey = self._group[best], best
        else:
            gkey = dc * 4 + flags
        ids = self._gorder[g[0]:g[1]]
        if gkey not in self._trees:
            from scipy.spatial import cKDTree
            self._trees[gkey] = cKDTree(self._context_feats(ids))
        q = np.concatenate([c_a - c_prev if c_prev is not None else np.zeros(2),
                            c_next - c_b if c_next is not None else np.zeros(2)])
        k = min(48, len(ids))
        _, nn = self._trees[gkey].query(q, k=k)
        cand = ids[np.atleast_1d(nn)]
        if exclude_word >= 0:
            kept = cand[self.leg_word[cand] != exclude_word]
            cand = kept if len(kept) else cand
        self.stats[kind] += 1
        return cand, kind == "near_vector"

    def synth(self, seq, rng, exclude_word=-1):
        """Simulated swipe for a key-slot sequence. Returns (xy [T, 2] float32, aspect)."""
        c = self.cen[np.asarray(seq)]
        L = len(seq)
        if L == 1:
            ids = np.nonzero(self.tap_key == seq[0])[0]
            if exclude_word >= 0 or len(ids) == 0:
                ids = np.arange(len(self.tap_key))
            j = ids[rng.integers(len(ids))]
            P = self.xy[self.tap_start[j]: self.tap_start[j] + self.tap_n[j]].astype(np.float64)
            return (P - self.cen[self.tap_key[j]] + c[0]).astype(np.float32), float(self.tap_aspect[j])
        legs, style, aspect = [], None, 1.0
        for i in range(L - 1):
            cand, warp = self._candidates(c[i - 1] if i > 0 else None, c[i], c[i + 1],
                                          c[i + 2] if i + 2 < L else None, exclude_word)
            sub = cand if len(cand) <= 16 else cand[rng.integers(0, len(cand), 16)]
            if style is None:
                j = sub[rng.integers(len(sub))]
                style, aspect = self.leg_style[j], float(self.leg_aspect[j])
            else:  # keep speed and sloppiness consistent along the word
                j = sub[np.argmin(((self.leg_style[sub] - style) ** 2).sum(1))]
            P = self.xy[self.leg_start[j]: self.leg_start[j] + self.leg_n[j] + 1].astype(np.float64)
            a, b = self.cen[self.leg_a[j]], self.cen[self.leg_b[j]]
            if warp:  # rotate/scale the donor's key-to-key vector onto ours
                va, vb = complex(*(b - a)), complex(*(c[i + 1] - c[i]))
                z = (P[:, 0] - a[0] + 1j * (P[:, 1] - a[1])) * (vb / va)
                P = np.stack([z.real + c[i, 0], z.imag + c[i, 1]], 1)
            else:
                P = P - a + c[i]
            legs.append(P)
        # make consecutive legs meet: at each inner key keep the offset of one of the two legs
        start_off = [P[0] - c[i] for i, P in enumerate(legs)]
        end_off = [P[-1] - c[i + 1] for i, P in enumerate(legs)]
        joint = [start_off[0]] + [end_off[i - 1] if rng.random() < 0.5 else start_off[i] for i in range(1, L - 1)] + [end_off[-1]]
        parts, cuts = [], []
        for i, P in enumerate(legs):
            tau = np.linspace(0.0, 1.0, len(P))[:, None]
            P = P + (joint[i] - start_off[i]) * (1 - tau) + (joint[i + 1] - end_off[i]) * tau
            parts.append(P if i == 0 else P[1:])
            if i:
                cuts.append(sum(len(p) for p in parts[:-1]) - 1)
        out = np.concatenate(parts, 0)
        if len(out) > 4:  # soften the velocity jump at the joints
            sm = out.copy()
            sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
            for q in cuts:
                lo, hi = max(1, q - 2), min(len(out) - 1, q + 3)
                out[lo:hi] = sm[lo:hi]
        if len(out) > SYNTH_T_MAX:  # same policy as preprocessing of real swipes: squeeze in time
            pos = np.linspace(0, len(out) - 1, SYNTH_T_MAX)
            out = np.stack([np.interp(pos, np.arange(len(out)), out[:, k]) for k in (0, 1)], 1)
        return out.astype(np.float32), aspect
