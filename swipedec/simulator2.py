"""Trace simulator v2: stitch new swipes from the longest real pieces available.

v1 (simulator.py) joins single key-to-key legs, so a 7-key word has 5 joints.
Here a word is covered greedily with the longest runs of keys whose geometry
occurs in a real swipe (up to 7 legs in one piece; a whole real swipe if the
word's geometry exists). Consecutive pieces overlap by one leg and are
cross-faded in the middle of that leg, so every corner of the result comes
from a real swipe that had the same key before and after it.
"""
from __future__ import annotations

import numpy as np

from .simulator import SYNTH_T_MAX, LegLibrary, disp_code

NMAX = 7
_MASK = (1 << 64) - 1
_P1, _P2 = 1315423911, 2654435761


def _resample(P, m):
    """P [k+1, 2] -> [m+1, 2], evenly in time."""
    if len(P) == m + 1:
        return P
    src = np.linspace(0.0, 1.0, len(P))
    dst = np.linspace(0.0, 1.0, m + 1)
    return np.stack([np.interp(dst, src, P[:, 0]), np.interp(dst, src, P[:, 1])], 1)


class ChunkLibrary(LegLibrary):
    def __init__(self, path, word_parity=None):
        super().__init__(path, word_parity)
        n_legs = len(self.leg_dc)
        dc = self.leg_dc.astype(np.uint64)
        is_start = self.leg_prev == 0
        is_last = self.leg_next == 0
        keys, legs = [], []
        h, valid = dc.copy(), np.ones(n_legs, dtype=bool)
        with np.errstate(over="ignore"):
            for n in range(1, NMAX + 1):
                if n > 1:
                    k = n_legs - (n - 1)
                    nv = np.zeros(n_legs, dtype=bool)
                    nh = np.zeros(n_legs, dtype=np.uint64)
                    if k > 0:
                        nv[:k] = valid[:k] & ~is_last[n - 2: n_legs - 1]
                        nh[:k] = h[:k] * np.uint64(_P1) + dc[n - 1:]
                    h, valid = nh, nv
                j = np.nonzero(valid)[0]
                st, en = is_start[j], is_last[j + n - 1]
                for fs, fe, m in ((0, 0, None), (1, 0, st), (0, 1, en), (1, 1, st & en)):
                    jj = j if m is None else j[m]
                    keys.append(h[jj] * np.uint64(_P2) + np.uint64(n * 4 + fs * 2 + fe))
                    legs.append(jj.astype(np.int32))
        keys, legs = np.concatenate(keys), np.concatenate(legs)
        order = np.argsort(keys, kind="stable")
        self._ck, first = np.unique(keys[order], return_index=True)
        self._cb = np.append(first, len(order))
        self._cl = legs[order]
        self.chunk_stats = np.zeros(NMAX + 2, dtype=np.int64)   # legs supplied by pieces of 1..NMAX legs; last: nearest-geometry fallback

    def _lookup(self, dcs, fs, fe):
        h = dcs[0]
        for d in dcs[1:]:
            h = (h * _P1 + d) & _MASK
        key = np.uint64((h * _P2 + (len(dcs) * 4 + fs * 2 + fe)) & _MASK)
        i = int(np.searchsorted(self._ck, key))
        if i < len(self._ck) and self._ck[i] == key:
            return self._cl[self._cb[i]: self._cb[i + 1]]
        return None

    def synth(self, seq, rng, exclude_word=-1):
        L = len(seq)
        if L == 1:
            return super().synth(seq, rng, exclude_word)
        c = self.cen[np.asarray(seq)]
        dcs = [int(x) for x in disp_code(c[1:] - c[:-1])]
        nl = L - 1
        pieces = []          # (points, frame index of each key inside the piece, overlaps the previous piece's last leg)
        a, overlap, style, aspect = 0, False, None, 1.0
        while a < nl:
            found = None
            for n in range(min(NMAX, nl - a), (2 if overlap else 1) - 1, -1):
                cand = self._lookup(dcs[a: a + n], int(a == 0), int(a + n == nl))
                if cand is not None and exclude_word >= 0:
                    cand = cand[self.leg_word[cand] != exclude_word]
                if cand is not None and len(cand):
                    found = (cand, n)
                    break
            warp = False
            if found is None:
                if overlap:      # nothing longer continues from here: start a fresh piece after the previous one
                    overlap = False
                    a += 1
                    continue
                cand, warp = self._candidates(c[a - 1] if a > 0 else None, c[a], c[a + 1], c[a + 2] if a + 2 < L else None, exclude_word)
                n = 1
                self.chunk_stats[NMAX + 1] += 1
            else:
                cand, n = found
                self.chunk_stats[n] += n - (1 if overlap else 0)
            sub = cand if len(cand) <= 16 else cand[rng.integers(0, len(cand), 16)]
            if style is None:
                j = int(sub[rng.integers(len(sub))])
                style, aspect = self.leg_style[j], float(self.leg_aspect[j])
            else:
                j = int(sub[np.argmin(((self.leg_style[sub] - style) ** 2).sum(1))])
            bounds = np.concatenate([[0], np.cumsum(self.leg_n[j: j + n])]).astype(np.int64)
            P = self.xy[self.leg_start[j]: self.leg_start[j] + bounds[-1] + 1].astype(np.float64)
            a0, b0 = self.cen[self.leg_a[j]], self.cen[self.leg_b[j]]
            if warp:
                va, vb = complex(*(b0 - a0)), complex(*(c[a + 1] - c[a]))
                zz = (P[:, 0] - a0[0] + 1j * (P[:, 1] - a0[1])) * (vb / va)
                P = np.stack([zz.real + c[a, 0], zz.imag + c[a, 1]], 1)
            else:
                P = P - a0 + c[a]
            pieces.append((P, bounds, overlap))
            if a + n >= nl:
                break
            if n >= 2:
                a, overlap = a + n - 1, True
            else:
                a, overlap = a + n, False

        out, last_leg = pieces[0][0], int(pieces[0][1][-1] - pieces[0][1][-2])
        for P, bounds, ov in pieces[1:]:
            mB = int(bounds[1])
            if ov:   # cross-fade the shared leg in its middle
                A, B = out[-(last_leg + 1):], P[: mB + 1]
                m = max(1, int(round((last_leg + mB) / 2)))
                A, B = _resample(A, m), _resample(B, m)
                tau = np.linspace(0.0, 1.0, m + 1)
                w = np.clip((tau - 0.3) / 0.4, 0.0, 1.0)
                w = (w * w * (3 - 2 * w))[:, None]
                out = np.concatenate([out[:-(last_leg + 1)], (1 - w) * A + w * B, P[mB + 1:]], 0)
            else:    # joint at a key: bend the new piece's first leg so that it starts where the old one ended
                P = P.copy()
                tau = np.linspace(0.0, 1.0, mB + 1)[:, None]
                P[: mB + 1] += (out[-1] - P[0]) * (1 - tau)
                q = len(out) - 1
                out = np.concatenate([out, P[1:]], 0)
                if len(out) > 4:
                    sm = out.copy()
                    sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
                    lo, hi = max(1, q - 2), min(len(out) - 1, q + 3)
                    out[lo:hi] = sm[lo:hi]
            last_leg = int(bounds[-1] - bounds[-2])
        if len(out) > SYNTH_T_MAX:
            pos = np.linspace(0, len(out) - 1, SYNTH_T_MAX)
            out = np.stack([np.interp(pos, np.arange(len(out)), out[:, k]) for k in (0, 1)], 1)
        return out.astype(np.float32), aspect
