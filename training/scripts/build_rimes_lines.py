"""RIMES 2011 French handwritten text lines into the line-image cache (nc track, 2026-11-14).

Source: ICDAR 2011 French handwriting recognition competition, line task (a subset of RIMES:
fictitious letters to companies), Zenodo 10805048, CC BY-NC 4.0 -> nc reference only.
Official sets: 10,188 train, 1,138 validation, 778 test lines (Sets/*.txt).
Images are greyscale scans: binarised (Otsu) and cropped like KHATT, NOT mirrored (left to right).
Output: <out>/rimes_{train,valid,test}.npz + .meta.json, the format of train_arabic.py, run with
    python training/scripts/train_arabic.py --script latin --cache data/cache/rimes \
        --sets "rimes_train;rimes_valid;rimes_test" --run runs/opt/rimes
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import unicodedata
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.arabic import prepare_image  # noqa: E402

ZIP = ""


def process(args):
    split, lid = args
    z = zipfile.ZipFile(ZIP)
    base = "RIMES-2011-Lines"
    try:
        text = z.read(f"{base}/Transcriptions/{lid}.txt").decode("utf-8").strip()
        im = Image.open(io.BytesIO(z.read(f"{base}/Images/{lid}.jpg"))).convert("L")
    except KeyError:
        return None
    text = " ".join(unicodedata.normalize("NFC", text).split())
    arr = prepare_image(np.asarray(im), True, False, flip=False)
    if arr is None or not text:
        return None
    return split, lid, arr, text


def _init(path):
    global ZIP
    ZIP = path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    jobs = []
    for split, name in (("rimes_train", "TrainLines"), ("rimes_valid", "ValidationLines"), ("rimes_test", "TestLines")):
        ids = z.read(f"RIMES-2011-Lines/Sets/{name}.txt").decode("utf-8").split()
        jobs += [(split, i) for i in ids]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.zip,)) as ex:
        res = [r for r in ex.map(process, jobs, chunksize=32) if r]
    splits: dict[str, list] = {}
    for split, lid, arr, text in res:
        splits.setdefault(split, []).append((lid, arr, text))
    train_text = {t for _, _, t in splits["rimes_train"]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = {"jobs": len(jobs), "kept": len(res), "splits": {}}
    for s, xs in splits.items():
        widths = np.array([x[1].shape[1] for x in xs])
        np.savez(out / f"{s}.npz", imgs=np.concatenate([x[1] for x in xs], axis=1),
                 offsets=np.concatenate([[0], np.cumsum(widths)]))
        meta = [{"id": lid, "text": t, "seen_text": t in train_text} for lid, _, t in xs]
        (out / f"{s}.meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        info["splits"][s] = {"n": len(xs), "seen_text": sum(m["seen_text"] for m in meta),
                             "median_width": int(np.median(widths))}
    info["chars"] = "".join(sorted({c for xs in splits.values() for _, _, t in xs for c in t}))
    info["license"] = "RIMES 2011 lines (Zenodo 10805048), CC BY-NC 4.0; nc track only"
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
