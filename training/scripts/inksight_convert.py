"""InkSight trial (2026-11-14): Google's learned image-to-ink model against our overschrijf-tool.

Takes N word samples of an ink cache split, draws them as images exactly like
build_retrace_cache.py (line 70-110 px high, 2.5-5 px pen), and lets InkSight Small-p
(Derendering/InkSight-Small-p, Apache-2.0) derender them with the prompt
"Derender the ink: <label>" (the label is known when converting a dataset). The resulting ink
(224x224 token grid, no timing) gets constant-speed time like our tool and is written as a cache
split with the same ids, plus the id list. A recognizer trained on real ink then reads real,
traced and InkSight ink of the same words (evaluate.py --ids).

Runs in its own TensorFlow 2.17 environment (see the InkSight model card), e.g.
    /root/tfenv/bin/python training/scripts/inksight_convert.py --src data/cache/unipen/test \
        --cats 6,7 --n 2000 --out data/cache/unipen_is/test --ids-out runs/opt/inksight_ids.txt
Token decoding and padding are adapted from the InkSight colab:
https://github.com/google-research/inksight/blob/main/colab.ipynb
Copyright 2024 Google LLC. These portions retain their Apache-2.0 terms;
see NOTICE and LICENSES/Apache-2.0.txt. AsterInk changes include NumPy stroke
output, batch inference and cache conversion. Model weights and data have
separate release conditions, which must be reviewed before use or redistribution.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402
from asterink_ml.retrace import render  # noqa: E402

N_COORD = 224


def detokenize(text: str):
    toks = [int(t) for t in re.findall(r"<ink_token_(\d+)>", text)]
    per_dim = N_COORD + 1
    start = per_dim * 2
    strokes, cur, i = [], [], 0
    while i < len(toks):
        t = toks[i]
        if t == start:
            if cur:
                strokes.append(cur)
            cur, i = [], i + 1
        elif i + 1 < len(toks) and toks[i + 1] != start:
            x, y = t, toks[i + 1] - per_dim
            if 0 <= x <= N_COORD and 0 <= y <= N_COORD:
                cur.append((x, y))
            i += 2
        else:
            i += 1
    if cur:
        strokes.append(cur)
    return [np.array(s, np.float64) for s in strokes if len(s)]


def pad224(gray: np.ndarray):
    from PIL import Image
    im = Image.fromarray(gray).convert("RGB")
    w, h = im.size
    r = min(N_COORD / w, N_COORD / h)
    im = im.resize((max(int(w * r), 1), max(int(h * r), 1)))
    out = Image.new("RGB", (N_COORD, N_COORD), (255, 255, 255))
    out.paste(im, ((N_COORD - im.size[0]) // 2, (N_COORD - im.size[1]) // 2))
    return np.asarray(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--cats", default="6,7")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-out", required=True)
    a = ap.parse_args()
    import tensorflow as tf
    import tensorflow_text  # noqa: F401 - registers the ops the saved model needs
    from huggingface_hub import from_pretrained_keras
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)  # share the GPU with running trainings
    cats = set(a.cats.split(","))
    pool = []
    for stem in sorted(str(p)[: -len(".meta.jsonl")] for p in Path(a.src).glob("*.meta.jsonl")):
        F = np.load(stem + ".feats.npy", mmap_mode="r")
        S = np.load(stem + ".stroke.npy", mmap_mode="r")
        O = np.load(stem + ".offsets.npy")
        for i, line in enumerate(open(stem + ".meta.jsonl", encoding="utf-8")):
            m = json.loads(line)
            if m.get("cat") in cats:
                pool.append((m, np.asarray(F[O[i]:O[i + 1]], np.float64), np.asarray(S[O[i]:O[i + 1]])))
    rng = random.Random(2026)
    rng.shuffle(pool)
    pool = pool[: a.n]
    model = from_pretrained_keras("Derendering/InkSight-Small-p")
    cf = model.signatures["serving_default"]
    items, empty, t0 = [], 0, time.time()
    for b in range(0, len(pool), a.batch):
        chunk = pool[b:b + a.batch]
        imgs, prompts, scales = [], [], []
        for m, f, s in chunk:
            strokes = [f[s == k, :2] for k in np.unique(s)]
            height = max(float(np.ptp(f[:, 1])), 0.3)
            img = render(strokes, px_per_unit=rng.uniform(70, 110) / height, width=rng.uniform(2.5, 5.0))
            imgs.append(tf.io.encode_jpeg(pad224(img)))
            prompts.append(f"Derender the ink: {m['label']}")
        out = cf(**{"input_text": tf.constant(prompts, dtype=tf.string),
                    "image/encoded": tf.reshape(tf.stack(imgs), (len(imgs), 1))})
        for (m, _, _), txt in zip(chunk, out["output_0"].numpy()):
            strokes = detokenize(txt[0].decode())
            if not strokes:
                empty += 1
                continue
            timed, t = [], 0.0  # constant speed (~5 letter heights/s at this scale), 120 ms per lift
            for st in strokes:
                d = np.concatenate([[0.0], np.linalg.norm(np.diff(st, axis=0), axis=1)])
                tt = t + np.cumsum(d) / 0.05
                timed.append(np.column_stack([st, tt]))
                t = tt[-1] + 120.0
            feats, sid = normalize(timed, 0.15)
            if len(feats) >= 4:
                items.append((dict(m, inksight=True), feats, sid))
        if b % (a.batch * 20) == 0:
            print(json.dumps({"done": b + len(chunk), "sec": round(time.time() - t0)}), flush=True)
    write_shard(Path(a.out), 0, items)
    Path(a.ids_out).write_text("\n".join(m["id"] for m, _, _ in items), encoding="utf-8")
    info = {"src": a.src, "n": len(pool), "converted": len(items), "empty": empty,
            "sec": round(time.time() - t0), "model": "Derendering/InkSight-Small-p (Apache-2.0)"}
    (Path(a.out) / "info.json").write_text(json.dumps(info), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
