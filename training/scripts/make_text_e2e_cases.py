"""Cases for the end-to-end text test (test/textModel.test.ts): strokes + label from a cache split,
plus the Python reference (greedy CTC with the same ONNX encoder on the cached features).

    python training/scripts/make_text_e2e_cases.py --split data/cache/unipen/test --cats 6,7,8 \
        --onnx RUN/onnx-int8/encoder.onnx --vocab RUN/vocab.json --n 300 --out runs/text-e2e/latin.json
The strokes are rebuilt from the cached features (x, y in letter heights; time from the log-dt
feature), so the TypeScript side computes its own features from them. Dataset ink: the file goes
to runs/, never into git.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "scripts"))
from text_report import rates  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--cats", default="")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import onnxruntime as ort
    itos = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    cats = set(filter(None, a.cats.split(",")))
    pool = []
    for stem in sorted(str(p)[: -len(".meta.jsonl")] for p in Path(a.split).glob("*.meta.jsonl")):
        F = np.load(stem + ".feats.npy", mmap_mode="r")
        S = np.load(stem + ".stroke.npy", mmap_mode="r")
        O = np.load(stem + ".offsets.npy")
        for i, line in enumerate(open(stem + ".meta.jsonl", encoding="utf-8")):
            m = json.loads(line)
            if not cats or m.get("cat") in cats:
                pool.append((m, np.asarray(F[O[i]:O[i + 1]], np.float32), np.asarray(S[O[i]:O[i + 1]], np.int64)))
    random.Random(2026).shuffle(pool)
    pool = pool[: a.n]
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    cases, pairs = [], []
    for m, f, s in pool:
        out = dict(zip(names, sess.run(None, {"feats": f[None], "lengths": np.array([len(f)], np.int64), "stroke": s[None]})))
        lp, n = out["ctc_logprobs"][0], int(out["enc_lengths"][0])
        prev, hyp = 0, ""
        for k in lp[:n].argmax(-1).tolist():
            if k != prev and k != 0:
                hyp += itos[k]
            prev = k
        pairs.append((m["label"], hyp))
        t = np.cumsum(np.expm1(np.clip(f[:, 6].astype(np.float64), 0, None) * 5))  # inverse of log1p(dt)/5
        strokes = [[[float(x), float(y), float(tt)] for x, y, tt in zip(f[s == k, 0], f[s == k, 1], t[s == k])]
                   for k in np.unique(s)]
        cases.append({"label": m["label"], "strokes": strokes})
    ref = rates(pairs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"python_greedy": ref, "cases": cases}), encoding="utf-8")
    print(json.dumps(ref))


if __name__ == "__main__":
    main()
