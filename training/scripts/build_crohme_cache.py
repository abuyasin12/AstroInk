"""Preprocess CROHME InkML (online handwritten math competition data) into the sharded cache.

CROHME (CC BY-NC-SA 3.0, TC11/IAPR) is the benchmark on which MyScript (79.15%) and
USTC-iFLYTEK (80.73%) report expression rates (CROHME 2019, Mahdavi et al., ICDAR 2019).
Usage (on the pod):
    python training/scripts/build_crohme_cache.py --src DIR --out data/cache/crohme/test2019
The expression label is the root-level <annotation type="truth"> LaTeX (traceGroups carry
per-symbol truths that must not overwrite it), normalised to MathWriting conventions with
asterink_ml/latexnorm.py so that our model output and the reference are compared in the same
notation. Formulas whose LaTeX cannot be normalised or uses tokens outside our vocabulary are
skipped and counted (reported in info.json).
nc track only (non-commercial licence).
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.latexnorm import Unsupported, normalize_latex  # noqa: E402
from asterink_ml.preprocess import letter_height, normalize  # noqa: E402

NS = "{http://www.w3.org/2003/InkML}"
VOCAB = set(json.loads((ROOT / "runs" / "pod" / "nc-v1" / "vocab.json").read_text(encoding="utf-8")))


MS_PER_STEP, MS_GAP = 14.0, 230.0  # MathWriting train medians: per 0.15 letter heights, between strokes


def synthetic_time(strokes):
    """CROHME InkML has no time channel; our model uses the time feature. Give the ink the
    median MathWriting pen speed and pause between strokes, so missing time is not read as
    'no pause at all'."""
    h = letter_height(strokes)
    t0, out = 0.0, []
    for s in strokes:
        d = np.concatenate([[0.0], np.linalg.norm(np.diff(s[:, :2], axis=0), axis=1)]) / h
        t = t0 + np.cumsum(d) / 0.15 * MS_PER_STEP
        s = s.copy(); s[:, 2] = t
        out.append(s)
        t0 = t[-1] + MS_GAP
    return out


def load(path: str):
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError:
        return None, "xml"
    truth = None
    for el in root:  # root-level annotations only
        if el.tag.removeprefix(NS) == "annotation" and el.get("type") == "truth":
            truth = (el.text or "").strip()
            break
    if not truth:
        return None, "no-truth"
    strokes = []
    for tr in root.iter(NS + "trace"):
        rows = []
        for chunk in (tr.text or "").strip().split(","):
            p = chunk.split()
            if len(p) >= 2:
                rows.append((float(p[0]), float(p[1]), float("nan")))
        if rows:
            strokes.append(np.asarray(rows))
    if not strokes:
        return None, "no-ink"
    raw = truth.strip().strip("$").strip()
    try:
        label = normalize_latex(raw, VOCAB)
    except (Unsupported, RecursionError):
        return None, "label"
    strokes = synthetic_time(strokes)
    feats, stroke = normalize(strokes, 0.15)
    meta = {"id": "crohme-" + Path(path).stem, "label": label, "raw": raw, "n_strokes": len(strokes)}
    return (meta, feats, stroke), None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(str(p) for p in Path(a.src).glob("*.inkml"))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(load, files, chunksize=64))
    items = [r for r, _ in res if r is not None]
    skipped: dict[str, int] = {}
    examples: dict[str, list[str]] = {}
    for (r, why), f in zip(res, files):
        if why:
            skipped[why] = skipped.get(why, 0) + 1
            examples.setdefault(why, []).append(Path(f).name)
    out = Path(a.out)
    write_shard(out, 0, items)
    info = {"src": a.src, "files": len(files), "kept": len(items), "skipped": skipped,
            "examples": {k: v[:5] for k, v in examples.items()},
            "license": "CROHME, CC BY-NC-SA 3.0 (TC11/IAPR); nc track only"}
    (out / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
