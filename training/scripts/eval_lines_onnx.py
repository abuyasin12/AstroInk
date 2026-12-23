"""CER of exported line-image models (fp32 / int8 / fp16 ONNX) with greedy CTC on a cache set.

    python training/scripts/eval_lines_onnx.py --script arabic --cache data/cache/arabic2 --set khatt_val \
        --onnx runs/opt/arabic-mu/onnx/lines.onnx runs/opt/arabic-mu/onnx/lines.int8.onnx --limit 600
Checks that a quantised model loses nothing that matters before it goes to the browser.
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
import train_arabic as TA  # noqa: E402
from asterink_ml.arabic import visual_order  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=("arabic", "latin"), required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=600)
    a = ap.parse_args()
    import onnxruntime as ort
    TA.RTL = a.script == "arabic"
    data = TA.load(Path(a.cache), a.set)[: a.limit]
    for path in a.onnx:
        itos = json.loads((Path(path).parent / "itos.json").read_text(encoding="utf-8"))
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        hyps = []
        for img, _ in data:
            w = (img.shape[1] + 3) // 4 * 4
            x = np.zeros((1, 1, 64, w), np.float32)
            x[0, 0, :, : img.shape[1]] = img / 255.0
            lp = sess.run(None, {"image": x})[0][0][: img.shape[1] // 4]
            prev, chars = 0, []
            for k in lp.argmax(-1).tolist():
                if k != prev and k != 0:
                    chars.append(itos[k])
                prev = k
            s = "".join(chars)
            hyps.append(visual_order(s) if TA.RTL else s)
        print(json.dumps({"onnx": path, "set": a.set, **TA.report(data, hyps)["kitab"]}), flush=True)


if __name__ == "__main__":
    main()
