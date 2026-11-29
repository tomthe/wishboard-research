"""Train the generative trace simulator (flow matching) on real swipes.

Usage: python scripts/train_flowgen.py --train data/proc/s1_train_A.npz --run runs/flowgen_A --steps 40000
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.flowgen import NOISE_STD, FlowGen, prepare  # noqa: E402
from swipedec.model import SwipeSet, geo_relabel  # noqa: E402
from swipedec.simulator import slot_centres  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    args = ap.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    ds = SwipeSet(args.train, dev)
    z = np.load(args.train)
    ok = (z["lengths"] < 256) & (z["target_lengths"] >= 1)
    if "align_mean_dist" in z.files:
        ok &= z["align_mean_dist"] <= 1.2          # drop swipes that do not follow their word
    valid = torch.from_numpy(np.nonzero(ok)[0]).to(dev)
    cen = torch.from_numpy(slot_centres()).float().to(dev)

    model = FlowGen(args.d, args.layers).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    log = open(run / "log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"train swipes {len(valid)} of {ds.n}; params {sum(p.numel() for p in model.parameters())/1e6:.2f}M; args {vars(args)}")

    def batch(n):
        idx = valid[torch.randint(0, len(valid), (n,), device=dev)]
        xy, L, mask = ds.batch(idx)
        tgt, tl = ds.targets[idx], ds.target_lengths[idx]
        # mirrored / shifted keyboards widen the range of key geometries; no time reversal (start and end differ)
        xy, tgt = geo_relabel(xy, mask, L, tgt, tl, p_identity=0.3, p_reverse=0.0)
        return prepare(xy, L, tgt, tl.clamp(min=1), cen) + (torch.log(L.float()),)

    t0, run_loss = time.time(), 0.0
    for step in range(1, args.steps + 1):
        x1, base, centres, key_mask, arc, total, logL = batch(args.bs)
        r1 = x1 - base
        r0 = NOISE_STD * torch.randn_like(r1)
        tau = torch.rand(args.bs, device=dev)
        xt = base + (1 - tau)[:, None, None] * r0 + tau[:, None, None] * r1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(xt, base, tau, centres, key_mask, arc, total, logL)
        loss = ((v.float() - (r1 - r0)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 0.001)
        run_loss += loss.item()
        if step % 2000 == 0 or step == args.steps:
            say(f"step {step} loss {run_loss / (2000 if step % 2000 == 0 else step % 2000):.4f} {time.time()-t0:.0f}s")
            run_loss = 0.0
    # how long a swipe takes, from its geometry: log(frames) ~ a + b*log(1 + path length) + c*keys, plus spread
    with torch.no_grad():
        feats, ys, asp = [], [], []
        for _ in range(100):
            x1, base, centres, key_mask, arc, total, logL = batch(2048)
            feats.append(torch.stack([torch.ones_like(total), torch.log1p(total), key_mask.sum(1).float()], 1))
            ys.append(logL)
        A, y = torch.cat(feats), torch.cat(ys)
        coef = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
        resid = (y - A @ coef).cpu().numpy()
    torch.save({"model": ema.state_dict(), "d": args.d, "layers": args.layers, "dur_coef": coef.cpu().numpy(),
                "dur_resid": np.random.default_rng(0).choice(resid, 20000), "aspect": z["aspect"][:: max(1, len(z["aspect"]) // 20000)]}, run / "last.pt")
    say(f"duration model coef {coef.cpu().numpy().round(3).tolist()} residual sd {resid.std():.3f}; saved")


if __name__ == "__main__":
    main()
