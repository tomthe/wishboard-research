"""Cut the real training swipes into legs for the simulator.

Usage: python scripts/build_leg_library.py data/proc/s1_train.npz data/sim/legs_s1_train.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swipedec.model import SwipeSet  # noqa: E402
from swipedec.simulator import build_library  # noqa: E402

src, out = sys.argv[1], Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)
lib = build_library(SwipeSet(src, torch.device("cuda")))
np.savez(out, **lib)
md = lib["align_mean_dist"]
print(f"{len(lib['leg_start'])} legs from {int(lib['n_traces'][0])} swipes, {len(lib['tap_key'])} single-key swipes; "
      f"{len(np.unique(lib['leg_code']))} distinct leg contexts; "
      f"aligned distance to key centre (key widths): median {np.median(md):.2f}, 90% {np.quantile(md, .9):.2f}, 99% {np.quantile(md, .99):.2f}")
