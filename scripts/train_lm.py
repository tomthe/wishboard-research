"""Train the context language model on the encoded German text.

Usage: python scripts/train_lm.py --data data/lm/de --run runs/lm_de_v0 --steps 40000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.gpuwait import retry_on_oom, wait_for_gpu  # noqa: E402
from swipedec.lm import LM  # noqa: E402

MIX = {"subtitles": 0.65, "leipzig": 0.30, "tatoeba": 0.05}
VAL_TOKENS = 200_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=64)
    args = ap.parse_args()

    dev = torch.device("cuda")
    wait_for_gpu(18)
    torch.manual_seed(0)
    data, run = Path(args.data), Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(data / "meta.json"))
    streams, vals = {}, {}
    for name in meta["sources"]:
        a = torch.from_numpy(np.fromfile(data / f"{name}.bin", dtype=np.uint16).astype(np.int16)).to(dev)  # ids < 32768
        streams[name], vals[name] = a[:-VAL_TOKENS], a[-VAL_TOKENS:]
    names = list(streams)
    probs = torch.tensor([MIX.get(n, 0.1) for n in names])
    probs = probs / probs.sum()
    model = LM(meta["vocab"], args.d, args.layers, args.heads, args.ctx).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    warm = 1000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"params {n_par/1e6:.2f}M vocab {meta['vocab']} tokens {{{', '.join(f'{n}: {len(streams[n])/1e6:.0f}M' for n in names)}}} args {vars(args)}")
    ar = torch.arange(args.ctx + 1, device=dev)

    def batch():
        src = torch.multinomial(probs, args.bs, replacement=True)
        out = torch.empty(args.bs, args.ctx + 1, dtype=torch.long, device=dev)
        for k, name in enumerate(names):
            rows = (src == k).nonzero().squeeze(1).to(dev)
            if len(rows):
                off = torch.randint(0, len(streams[name]) - args.ctx - 1, (len(rows),), device=dev)
                out[rows] = streams[name][off[:, None] + ar[None, :]].long()
        return out

    @torch.no_grad()
    def validate():
        model.eval()
        res = {}
        for name in names:
            v = vals[name][: (VAL_TOKENS // (args.ctx + 1)) * (args.ctx + 1)].view(-1, args.ctx + 1).long()
            tot = 0.0
            for i in range(0, len(v), 1024):
                x = v[i:i + 1024]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x[:, :-1])
                tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
            res[name] = tot / (len(v) * args.ctx)
        model.train()
        return res

    t0, run_loss = time.time(), 0.0
    for step in range(1, args.steps + 1):
        def forward_backward():
            x = batch()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            return loss

        loss = retry_on_oom(forward_backward)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % 2000 == 0 or step == args.steps:
            v = retry_on_oom(validate)
            say(f"step {step} train_loss {run_loss/2000:.3f} val_loss_per_token {{{', '.join(f'{k}: {x_:.3f}' for k, x_ in v.items())}}} {time.time()-t0:.0f}s")
            run_loss = 0.0
            torch.save({"model": model.state_dict(), "vocab": meta["vocab"], "d": args.d, "layers": args.layers,
                        "heads": args.heads, "ctx": args.ctx, "step": step}, run / "last.pt")
    json.dump({"val": v, **vars(args)}, open(run / "result.json", "w"))


if __name__ == "__main__":
    main()
