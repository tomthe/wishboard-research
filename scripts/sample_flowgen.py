"""Draw simulated swipes from the generative simulator, in the format of the preprocessed real ones.

Same words as a real split:   python scripts/sample_flowgen.py --ckpt runs/flowgen_A/last.pt --out data/sim/flow_en_B --like data/proc/s1_train_B.npz
Words from a frequency list:  python scripts/sample_flowgen.py --ckpt ... --out data/sim/flow_de --lang de --layout qwertz --n 1000000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.flowgen import CENTRE, FlowGen, sample, skeleton  # noqa: E402
from swipedec.layouts import key_sequence  # noqa: E402
from swipedec.simulator import slot_centres  # noqa: E402

L_MAX, T_CAP = 48, 400


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--like")
    ap.add_argument("--lang")
    ap.add_argument("--lexicon")
    ap.add_argument("--layout", default="qwerty")
    ap.add_argument("--n", type=int, default=1000000)
    ap.add_argument("--vocab-size", type=int, default=300000)
    ap.add_argument("--power", type=float, default=0.7)
    ap.add_argument("--max-keys", type=int, default=L_MAX, help="only words with at most this many keys (short-word sets)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=24)
    args = ap.parse_args()
    from swipedec.gpuwait import retry_on_oom, wait_for_gpu
    wait_for_gpu(5)   # other jobs share the card
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    model = FlowGen(ck["d"], ck["layers"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    cen = torch.from_numpy(slot_centres()).float().to(dev)
    c0 = torch.tensor(CENTRE, device=dev)

    words = None
    if args.like:
        z = np.load(args.like)
        tg, tlen = z["targets"], z["target_lengths"]
        seqs = [tg[r, : tlen[r]].tolist() for r in range(len(tlen))]
    else:
        if args.lexicon:
            import polars as pl
            lx = pl.read_parquet(args.lexicon).with_columns(pl.col("word").str.to_lowercase()).group_by("word").agg(pl.col("freq").sum())
            freq = dict(zip(lx["word"].to_list(), lx["freq"].to_list()))
        else:
            import wordfreq
            freq = wordfreq.get_frequency_dict(args.lang, "best")
        top = sorted(freq.items(), key=lambda kv: -kv[1])[: args.vocab_size]
        vocab, ks, p = [], [], []
        for w, f in top:
            s = key_sequence(w, args.layout)
            if s and len(s) <= min(L_MAX, args.max_keys):
                vocab.append(w); ks.append(s); p.append(f ** args.power)
        pick = rng.choice(len(vocab), size=args.n, p=np.asarray(p) / np.sum(p))
        seqs = [ks[i] for i in pick]
        words = [vocab[i] for i in pick]

    n = len(seqs)
    tl = np.array([len(s) for s in seqs])
    tgt = np.zeros((n, L_MAX), dtype=np.int64)
    for i, s in enumerate(seqs):
        tgt[i, : len(s)] = s
    order = np.argsort(tl, kind="stable")
    traces = [None] * n
    coef = torch.from_numpy(ck["dur_coef"]).float().to(dev)
    resid = ck["dur_resid"]
    t0 = time.time()
    for i in range(0, n, args.bs):
        rows = order[i:i + args.bs]
        K = max(2, int(tl[rows].max()))
        t = torch.from_numpy(tgt[rows, :K]).to(dev)
        key_mask = torch.arange(K, device=dev)[None, :] < torch.from_numpy(tl[rows]).to(dev)[:, None]
        centres = (cen[t] - c0) * key_mask[..., None]
        _, _, total = skeleton(centres, key_mask)
        feats = torch.stack([torch.ones_like(total), torch.log1p(total), key_mask.sum(1).float()], 1)
        logL = feats @ coef + torch.from_numpy(rng.choice(resid, len(rows))).float().to(dev)
        frames = logL.exp().round().clamp(min=2, max=T_CAP).long()
        frames = torch.maximum(frames, key_mask.sum(1))            # at least one frame per key
        pts = (retry_on_oom(lambda: sample(model, centres, key_mask, torch.log(frames.float()), args.steps)) + c0).cpu().numpy()
        if (i // args.bs) % 50 == 0:
            print(f"{i}/{n} {time.time()-t0:.0f}s", flush=True)
        src = np.linspace(0.0, 1.0, pts.shape[1])
        for j, r in enumerate(rows):
            m = int(frames[j])
            dst = np.linspace(0.0, 1.0, m)
            traces[r] = np.stack([np.interp(dst, src, pts[j, :, 0]), np.interp(dst, src, pts[j, :, 1])], 1).astype(np.float32)
    lengths = np.array([len(t) for t in traces], dtype=np.int32)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".npz"), xy=np.concatenate(traces), offsets=offsets, lengths=lengths, targets=tgt.astype(np.int8),
             target_lengths=tl.astype(np.int32), aspect=rng.choice(ck["aspect"], n).astype(np.float32))
    if words is not None:
        out.with_suffix(".words.txt").write_text("\n".join(words), encoding="utf-8")
    print(f"{n} swipes in {time.time()-t0:.0f}s; median length {int(np.median(lengths))} frames")


if __name__ == "__main__":
    main()
