"""Greedy-CTC CER of exported ink encoders (fp32 / int8 ONNX) on a cache split (text models).

    python training/scripts/eval_ink_onnx.py --split data/cache/casia2/test13 --vocab RUN/vocab.json \
        --onnx RUN/onnx/encoder.onnx RUN/onnx-int8/encoder.onnx --limit 500
Reads the cached features directly (no torch needed), runs the encoder graph (feats, lengths,
stroke -> ctc_logprobs) and reports CER/line accuracy per graph.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))
from text_report import rates  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=500)
    a = ap.parse_args()
    import onnxruntime as ort
    itos = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    samples = []
    for stem in sorted(str(p)[: -len(".meta.jsonl")] for p in Path(a.split).glob("*.meta.jsonl")):
        F = np.load(stem + ".feats.npy", mmap_mode="r")
        S = np.load(stem + ".stroke.npy", mmap_mode="r")
        O = np.load(stem + ".offsets.npy")
        for i, line in enumerate(open(stem + ".meta.jsonl", encoding="utf-8")):
            samples.append((json.loads(line)["label"], np.asarray(F[O[i]:O[i + 1]], np.float32),
                            np.asarray(S[O[i]:O[i + 1]], np.int64)))
            if len(samples) >= a.limit:
                break
        if len(samples) >= a.limit:
            break
    for path in a.onnx:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [o.name for o in sess.get_outputs()]
        pairs = []
        for label, f, s in samples:
            out = dict(zip(names, sess.run(None, {"feats": f[None], "lengths": np.array([len(f)], np.int64),
                                                  "stroke": s[None]})))
            lp, n = out["ctc_logprobs"][0], int(out["enc_lengths"][0])
            prev, chars = 0, []
            for k in lp[:n].argmax(-1).tolist():
                if k != prev and k != 0:
                    chars.append(itos[k])
                prev = k
            pairs.append((label, "".join(chars)))
        print(json.dumps({"onnx": path, "mb": round(Path(path).stat().st_size / 1e6, 1), **rates(pairs)}), flush=True)


if __name__ == "__main__":
    main()
