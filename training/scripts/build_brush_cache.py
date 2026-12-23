"""Preprocess BRUSH (Brown University Stylus Handwriting) into the sharded cache.

BRUSH (Kotani, Tellex, Tompkin, ECCV 2020; https://dsd.cs.brown.edu/) holds 33,597 short English
lines (mostly two words) from 170 writers, as online ink. Licence: "may only be used for
non-commercial research purposes" -> nc track only, like MathWriting. Download (on the pod):
    gdown 1NIIXDfmpUhI6i80Dg2363PIdllY7FRVQ -O brush.zip && unzip -q brush.zip
Usage:
    python training/scripts/build_brush_cache.py --src /root/brush/BRUSH --out data/cache/brush
Writes brush/{train,valid,test}: writer-disjoint (valid and test writers never appear in train).
Every writer copied the same 488 common words, so test lines can contain words seen in training;
meta "seen_text" marks test lines whose exact text occurs in train, so both can be reported.

Each file is a pickle of [sentence, drawing (N,3: x, y, end-of-stroke), per-point char labels].
The points lie on a 10 ms grid (README), which gives the time channel. Pickle can run code, so
the files are read with an unpickler that only builds numpy arrays and plain Python values.
Only the base files are used, not the *_resample20/25 variants.
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402

MS_PER_POINT = 10.0
ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("builtins", "list"), ("builtins", "str")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refusing {module}.{name}")
        return super().find_class(module, name)


def load(path: str):
    try:
        sentence, drawing, _ = SafeUnpickler(io.BytesIO(Path(path).read_bytes())).load()
    except Exception as e:  # noqa: BLE001 - count and skip anything unexpected
        return None, type(e).__name__
    d = np.asarray(drawing, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 3 or len(d) < 2 or not isinstance(sentence, str) or not sentence.strip():
        return None, "shape"
    t = np.arange(len(d)) * MS_PER_POINT
    strokes, start = [], 0
    for i in np.flatnonzero(d[:, 2] > 0.5).tolist() + [len(d) - 1]:
        if i >= start:
            strokes.append(np.stack([d[start:i + 1, 0], d[start:i + 1, 1], t[start:i + 1]], axis=1))
            start = i + 1
    strokes = [s for s in strokes if len(s)]
    feats, stroke = normalize(strokes, 0.15)
    writer, drawing_id = Path(path).parent.name, Path(path).name
    meta = {"id": f"brush-{writer}-{drawing_id}", "label": sentence, "writer": writer, "n_strokes": len(strokes)}
    return (meta, feats, stroke), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--valid-writers", type=int, default=10)
    ap.add_argument("--test-writers", type=int, default=15)
    a = ap.parse_args()
    files = sorted(str(p) for p in Path(a.src).glob("*/*") if p.is_file() and "resample" not in p.name)
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(load, files, chunksize=64))
    skipped: dict[str, int] = {}
    for _, why in res:
        if why:
            skipped[why] = skipped.get(why, 0) + 1
    items = [r for r, _ in res if r is not None]
    writers = sorted({m["writer"] for m, _, _ in items}, key=lambda w: int(w) if w.isdigit() else w)
    random.Random(2026).shuffle(writers)
    valid_w = set(writers[: a.valid_writers])
    test_w = set(writers[a.valid_writers: a.valid_writers + a.test_writers])
    split = {"train": [], "valid": [], "test": []}
    for it in items:
        w = it[0]["writer"]
        split["valid" if w in valid_w else "test" if w in test_w else "train"].append(it)
    train_text = {m["label"] for m, _, _ in split["train"]}
    for name in ("valid", "test"):
        for m, _, _ in split[name]:
            m["seen_text"] = m["label"] in train_text
    out = Path(a.out)
    for name, its in split.items():
        for k in range(0, max(len(its), 1), 20000):
            write_shard(out / name, k // 20000, its[k:k + 20000])
    info = {"src": a.src, "files": len(files), "kept": len(items), "skipped": skipped,
            "writers": {"train": len(writers) - len(valid_w) - len(test_w), "valid": sorted(valid_w), "test": sorted(test_w)},
            "samples": {k: len(v) for k, v in split.items()},
            "unseen_text": {k: sum(not m["seen_text"] for m, _, _ in split[k]) for k in ("valid", "test")},
            "chars": "".join(sorted({c for m, _, _ in items for c in m["label"]})),
            "license": "BRUSH, non-commercial research use only (Kotani et al., ECCV 2020); nc track only"}
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
