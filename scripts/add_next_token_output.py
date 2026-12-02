"""Add the next-token output to the language model of an existing export bundle, without re-exporting it.

Usage: python scripts/add_next_token_output.py export/neural_v4s export/neural_v4n

lm.onnx gets a fifth output, last_lp [B, V]: log P(next token | everything up to the last position), for
every token. The phone uses it to predict the next word (the other outputs only score given words).
Bundles exported after 2026-12-01 have this output already (LMStepExport in export_neural.py); this script
adds it to an older bundle by taking the last row of the log-softmax the graph computes anyway. The other
outputs stay bit-identical, so golden.json remains valid. All other files are copied unchanged.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

FILES = ("encoder.onnx", "lexicon.bin", "tokenizer.txt", "golden.json")


def add_last_lp(src: Path, dst: Path) -> None:
    m = onnx.load(str(src))
    g = m.graph
    if any(o.name == "last_lp" for o in g.output):
        raise SystemExit(f"{src} already has the output last_lp")
    logsm = [n for n in g.node if n.op_type == "LogSoftmax"]
    if len(logsm) != 1:
        raise SystemExit(f"expected one LogSoftmax node, found {len(logsm)}")
    g.initializer.append(numpy_helper.from_array(np.array(-1, dtype=np.int64), "last_lp_index"))
    g.node.append(helper.make_node("Gather", [logsm[0].output[0], "last_lp_index"], ["last_lp"], axis=1, name="last_lp_gather"))
    g.output.append(helper.make_tensor_value_info("last_lp", TensorProto.FLOAT, ["B", None]))
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def check(src: Path, dst: Path) -> None:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1          # same arithmetic order in both sessions
    old = ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
    new = ort.InferenceSession(str(dst), so, providers=["CPUExecutionProvider"])
    shape = old.get_inputs()[1].shape                       # [layers, heads, P, head_dim]
    layers, heads, hd = shape[0], shape[1], shape[3]
    rng = np.random.default_rng(0)
    worst = 0.0
    for B, L, P in ((1, 1, 0), (1, 7, 0), (5, 4, 6), (48, 6, 15)):
        feed = {
            "ids": rng.integers(0, 16000, (B, L), dtype=np.int64),
            "past_k": rng.standard_normal((layers, heads, P, hd), dtype=np.float32),
            "past_v": rng.standard_normal((layers, heads, P, hd), dtype=np.float32),
        }
        a = old.run(None, feed)
        b = new.run(None, feed)
        for x, y in zip(a, b[:4]):
            if not np.array_equal(x, y):
                raise SystemExit("an existing output changed")
        last = b[4]
        assert last.shape[0] == B and abs(float(np.exp(last[0].astype(np.float64)).sum()) - 1.0) < 1e-3
        # last_lp must be what next_lp reports when the next token is given
        nxt = rng.integers(0, last.shape[1], (B, 1), dtype=np.int64)
        feed2 = dict(feed, ids=np.concatenate([feed["ids"], nxt], 1))
        ref = new.run(["next_lp"], feed2)[0][:, L - 1]
        worst = max(worst, float(np.abs(ref - last[np.arange(B), nxt[:, 0]]).max()))
    print(f"existing outputs identical; max |last_lp - next_lp| {worst:.2e}")
    if worst > 1e-3:
        raise SystemExit("last_lp does not match next_lp")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copyfile(src / f, dst / f)
    add_last_lp(src / "lm.onnx", dst / "lm.onnx")
    check(src / "lm.onnx", dst / "lm.onnx")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
