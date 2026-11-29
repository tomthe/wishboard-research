"""Train the trace encoder with CTC on preprocessed swipes.

Usage: python scripts/train_encoder.py --train data/proc/s1_train.npz --dev data/proc/s1_dev.npz --run runs/enc_v0
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.gpuwait import retry_io, retry_on_oom, wait_for_gpu  # noqa: E402
from swipedec.model import Encoder, SwipeSet, augment, featurize, geo_relabel, greedy_decode, trunc_ends  # noqa: E402


MAX_FRAMES = 512 * 160


def batches(ds, bs, shuffle, gen):
    """Batches of similar length; composition and order vary per epoch."""
    key = ds.lengths.float()
    if shuffle:
        key = key + 6.0 * torch.rand(ds.n, device=ds.device, generator=gen)
    order = torch.argsort(key)
    # cap frames per batch: long swipes get smaller batches, so memory stays bounded
    lens = ds.lengths[order].cpu().numpy()
    chunks, i, n = [], 0, len(lens)
    while i < n:
        j = min(i + bs, n)
        while j > i + 1 and int(lens[i:j].max()) * (j - i) > MAX_FRAMES:
            j = i + max(1, (j - i) * 3 // 4)
        chunks.append(order[i:j])
        i = j
    if shuffle:
        chunks = [chunks[i] for i in torch.randperm(len(chunks)).tolist()]
    return chunks


@torch.no_grad()
def evaluate(model, ds, bs=512):
    model.eval()
    hit = n = 0
    loss_sum = 0.0
    for idx in batches(ds, bs, False, None):
        xy, L, mask = ds.batch(idx)
        logp = model(featurize(xy, mask, ds.aspect[idx]), L)
        tl = ds.target_lengths[idx]
        loss_sum += F.ctc_loss(logp.transpose(0, 1), ds.targets[idx], L, tl, reduction="sum", zero_infinity=True).item()
        tg = ds.targets[idx].cpu().numpy()
        for hyp, t, k in zip(greedy_decode(logp, L), tg, tl.cpu().numpy()):
            hit += hyp == t[:k].tolist()
            n += 1
    return hit / n, loss_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="comma-separated npz files; append :geo to apply geo_relabel to that file")
    ap.add_argument("--dev", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--trunc-start", type=float, default=0.0, help="share of swipes that lose a random part of their start")
    ap.add_argument("--trunc-end", type=float, default=0.0, help="share of swipes that lose a random part of their end")
    ap.add_argument("--trunc-frac", type=float, default=0.15)
    ap.add_argument("--init", default=None, help="start from this checkpoint")
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke test)")
    args = ap.parse_args()

    dev = torch.device("cuda")
    wait_for_gpu(12)
    torch.manual_seed(0)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    tr, dv = SwipeSet(args.train.split(","), dev), SwipeSet(args.dev, dev)
    model = Encoder(args.d, args.layers).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev)["model"])
    n_par = sum(p.numel() for p in model.parameters())
    gen = torch.Generator(device=dev).manual_seed(0)
    # long swipes get smaller batches, so count the batches instead of dividing; 3% slack because the count varies per epoch
    steps_per_epoch = int(len(batches(tr, args.bs, True, gen)) * 1.03) + 1
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(msg):
        def write():   # the run folder is on a network drive that is sometimes away for a moment
            print(msg, flush=True)
            with open(run / "log.txt", "a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        retry_io(write)

    say(f"train {tr.n} dev {dv.n} params {n_par/1e6:.2f}M steps/epoch {steps_per_epoch} args {vars(args)}")
    best, step = 0.0, 0
    use_geo = bool(tr.geo.any())
    for epoch in range(args.epochs):
        model.train()
        t0, run_loss, run_n = time.time(), 0.0, 0
        for idx in batches(tr, args.bs, True, gen):
            def forward_backward():
                xy, L, mask = tr.batch(idx)
                tgt, tl = tr.targets[idx], tr.target_lengths[idx]
                if use_geo:
                    xy, tgt = geo_relabel(xy, mask, L, tgt, tl, enable=tr.geo[idx])
                feats = featurize(augment(xy, mask), mask, tr.aspect[idx])
                logp = model(feats, L)  # fp32: bf16 autocast makes the GRU ~8x slower here
                loss = F.ctc_loss(logp.transpose(0, 1), tgt, L, tl, zero_infinity=True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                return loss

            loss = retry_on_oom(forward_backward)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step + 1 < total:
                sched.step()
            run_loss += loss.item()
            run_n += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        acc, dloss = retry_on_oom(lambda: evaluate(model, dv))
        say(f"epoch {epoch+1} train_loss {run_loss/run_n:.4f} dev_loss {dloss:.4f} dev_keyseq_acc {acc:.4f} time {time.time()-t0:.0f}s")
        if acc > best:
            best = acc
            retry_io(lambda: torch.save({"model": model.state_dict(), "d": args.d, "layers": args.layers, "dev_keyseq_acc": acc, "epoch": epoch + 1}, run / "best.pt"))
        if args.max_steps and step >= args.max_steps:
            break
    say(f"best dev_keyseq_acc {best:.4f}")
    retry_io(lambda: json.dump({"best_dev_keyseq_acc": best, **vars(args)}, open(run / "result.json", "w")))


if __name__ == "__main__":
    main()
