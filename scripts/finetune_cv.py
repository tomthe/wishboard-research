"""Fine-tune a trained encoder on real German swipes, with cross-validation by session.

Each fold's encoder never sees the sessions (people) it is tested on. The fold
checkpoints are scored at word level with
    scripts/eval_context.py --fold-ckpts <run> ...
With --final the encoder is tuned on every real swipe instead (the one for the app).

Usage: python scripts/finetune_cv.py --init runs/enc_geo_synde/best.pt --real data/proc/s5_de --run runs/ft_a
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swipedec.gpuwait import retry_on_oom, wait_for_gpu  # noqa: E402
from swipedec.model import Encoder, SwipeSet, augment, featurize, geo_relabel, take_rows, trunc_ends  # noqa: E402
from train_encoder import batches, evaluate  # noqa: E402


def session_folds(sessions, k):
    """Whole sessions per fold, sizes balanced (largest sessions placed first)."""
    names, counts = np.unique(sessions, return_counts=True)
    fold_of, load = {}, np.zeros(k, dtype=np.int64)
    for i in np.argsort(-counts, kind="stable"):
        f = int(np.argmin(load))
        fold_of[names[i]] = f
        load[f] += counts[i]
    return np.array([fold_of[s] for s in sessions], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--real", required=True, help="prefix of the real swipes (.npz + .parquet with a session column)")
    ap.add_argument("--extra-real", default="", help="comma-separated npz files with more real swipes used in every fold")
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", default="data/proc/s1_train.npz:geo,data/sim/de_v1_*.npz",
                    help="comma-separated files/globs mixed in so the encoder does not forget; :geo as in train_encoder")
    ap.add_argument("--base-n", type=int, default=100000, help="swipes drawn per base entry (0: no base data)")
    ap.add_argument("--repeat", type=int, default=20, help="how often each real swipe occurs per epoch")
    ap.add_argument("--real-geo", action="store_true", help="apply geo_relabel to the real German swipes too")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--group-col", default="session", help="swipes with the same value stay in one fold (session: unseen people; sentence_id: unseen sentences of one person)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--trunc-start", type=float, default=0.0, help="share of swipes that lose a random part of their start")
    ap.add_argument("--trunc-end", type=float, default=0.0, help="share of swipes that lose a random part of their end")
    ap.add_argument("--trunc-frac", type=float, default=0.15, help="at most this share of the frames is cut")
    ap.add_argument("--short-repeat", type=int, default=0, help="extra repeats per epoch of real swipes of short words")
    ap.add_argument("--short-len", type=int, default=4, help="short word: at most this many keys")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="no cross-validation: tune on all real swipes, write final.pt")
    args = ap.parse_args()

    dev = torch.device("cuda")
    wait_for_gpu(5)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    rng = np.random.default_rng(0)
    meta = pl.read_parquet(args.real + ".parquet")
    n_real = len(meta)
    folds = session_folds(np.array([str(v) for v in meta[args.group_col].to_list()]), args.folds)
    np.save(run / "folds.npy", folds)
    base = []
    if args.base_n:
        for entry in args.base.split(","):
            geo = entry.endswith(":geo")
            files = sorted(glob.glob(entry[:-4] if geo else entry))
            per = max(1, args.base_n // len(files[:8]))
            for f in files[:8]:
                base.append(take_rows(f, max_n=per, rng=rng, geo=geo))
    extra = [take_rows(f, idx=np.tile(np.arange(len(np.load(f)["lengths"])), args.repeat)) for f in args.extra_real.split(",") if f]
    say(f"real {n_real} swipes, fold sizes {np.bincount(folds).tolist()}, base {sum(len(b['lengths']) for b in base)}, "
        f"extra real {sum(len(e['lengths']) for e in extra) // max(1, args.repeat)}, args {vars(args)}")
    ck = torch.load(args.init, map_location=dev)
    real_tl = np.load(args.real + ".npz")["target_lengths"]

    def tune(train_rows, test_rows, name):
        torch.manual_seed(args.seed)
        model = Encoder(ck["d"], ck["layers"]).to(dev)
        model.load_state_dict(ck["model"])
        rows = np.tile(train_rows, args.repeat)
        if args.short_repeat:
            short = train_rows[real_tl[train_rows] <= args.short_len]
            rows = np.concatenate([rows, np.tile(short, args.short_repeat)])
        real = take_rows(args.real + ".npz", idx=rows, geo=args.real_geo)
        tr = SwipeSet(base + extra + [real], dev)
        te = SwipeSet([take_rows(args.real + ".npz", idx=test_rows)], dev) if len(test_rows) else None
        before = evaluate(model, te)[0] if te else float("nan")
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        total = (int(len(batches(tr, args.bs, True, gen)) * 1.03) + 1) * args.epochs
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
        use_geo, step, t0 = bool(tr.geo.any()), 0, time.time()
        for epoch in range(args.epochs):
            model.train()
            run_loss = run_n = 0
            for idx in batches(tr, args.bs, True, gen):
                def forward_backward():
                    xy, L, mask = tr.batch(idx)
                    tgt, tl = tr.targets[idx], tr.target_lengths[idx]
                    if use_geo:
                        xy, tgt = geo_relabel(xy, mask, L, tgt, tl, enable=tr.geo[idx])
                    if args.trunc_start or args.trunc_end:
                        xy, mask, L = trunc_ends(xy, mask, L, tl, args.trunc_start, args.trunc_end, args.trunc_frac)
                    logp = model(featurize(augment(xy, mask), mask, tr.aspect[idx]), L)
                    loss = F.ctc_loss(logp.transpose(0, 1), tgt, L, tl, zero_infinity=True)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    return loss

                loss = retry_on_oom(forward_backward)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step + 1 < total:
                    sched.step()
                step += 1
                run_loss += loss.item()
                run_n += 1
            acc = retry_on_oom(lambda: evaluate(model, te))[0] if te else float("nan")
            say(f"{name} epoch {epoch+1} train_loss {run_loss/run_n:.4f} held-out key accuracy {before:.4f} -> {acc:.4f}  {time.time()-t0:.0f}s")
        torch.save({"model": model.state_dict(), "d": ck["d"], "layers": ck["layers"]}, run / f"{name}.pt")
        del tr, te, model
        torch.cuda.empty_cache()
        return before, acc

    if args.final:
        tune(np.arange(n_real), np.array([], dtype=np.int64), "final")
        return
    res = [tune(np.nonzero(folds != k)[0], np.nonzero(folds == k)[0], f"fold{k}") for k in range(args.folds)]
    w = np.bincount(folds) / n_real
    b, a = float(np.dot(w, [r[0] for r in res])), float(np.dot(w, [r[1] for r in res]))
    say(f"held-out key accuracy over all folds: {b:.4f} -> {a:.4f}")
    json.dump({"before": b, "after": a, **vars(args)}, open(run / "result.json", "w"))


if __name__ == "__main__":
    main()
