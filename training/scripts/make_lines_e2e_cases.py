"""Cases for test/textLines.test.ts: does the TypeScript line renderer draw ink the way the
line-image models were trained to read it?

There is no Arabic pen ink to test with, but for an image model the stroke order does not matter.
So the test lines (64 px images from the cache) are traced back to strokes with the
overschrijf-tool (asterink_ml/retrace.py), and TypeScript draws those strokes again
(renderLineImage) before recognition. The Python reference is the same ONNX model on the
original images (greedy CTC).

    python training/scripts/make_lines_e2e_cases.py --script arabic --cache data/cache/arabic2 \
        --set kitab_onlinekhatt --onnx RUN/onnx/lines.int8nolstm.onnx --out runs/text-e2e/arabic/cases.json
Dataset images: the output goes to runs/, never into git.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))
from asterink_ml.arabic import prepare_image  # noqa: E402
from asterink_ml.retrace import render, retrace  # noqa: E402
from text_report import rates  # noqa: E402


def visual_order(s):
    import re
    return re.sub(r"[0-9٠-٩۰-۹A-Za-z]+", lambda m: m.group(0)[::-1], s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=("arabic", "latin"), required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    rtl = a.script == "arabic"
    z = np.load(Path(a.cache) / f"{a.set}.npz")
    meta = json.loads((Path(a.cache) / f"{a.set}.meta.json").read_text(encoding="utf-8"))
    imgs, off = z["imgs"], z["offsets"]
    itos = json.loads((Path(a.onnx).parent / "itos.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    def greedy(img):
        w = (img.shape[1] + 3) // 4 * 4
        x = np.zeros((1, 1, 64, w), np.float32)
        x[0, 0, :, : img.shape[1]] = img / 255.0
        lp = sess.run(None, {"image": x})[0][0][: img.shape[1] // 4]
        prev, hyp = 0, ""
        for k in lp.argmax(-1).tolist():
            if k != prev and k != 0:
                hyp += itos[k]
            prev = k
        return visual_order(hyp) if rtl else hyp

    cases, pairs, traced_pairs = [], [], []
    for i in range(min(a.n, len(meta))):
        img = imgs[:, off[i]:off[i + 1]]
        text = meta[i]["text"]
        pairs.append((text, greedy(img)))
        page = img[:, ::-1] if rtl else img             # back to the writing direction
        up = np.kron(page, np.ones((3, 3), np.uint8))   # trace at 192 px: the thinning needs room
        strokes = retrace(255 - up, rtl=rtl)
        # the same traced strokes, drawn and prepared the way the training images were (reference
        # for the TypeScript renderer: tracing a 64 px image loses detail by itself)
        drawn = prepare_image(render([np.asarray(q)[:, :2] for q in strokes], px_per_unit=1.0, width=9.0), True,
                              False, flip=rtl)
        traced_pairs.append((text, greedy(drawn)))
        cases.append({"label": text, "strokes": [[[float(p[0]), float(p[1]), float(p[2])] for p in s] for s in strokes]})
    ref, traced = rates(pairs), rates(traced_pairs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"python_greedy": ref, "python_traced": traced, "rtl": rtl, "cases": cases},
                                      ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps({"images": ref, "traced": traced}))


if __name__ == "__main__":
    main()
