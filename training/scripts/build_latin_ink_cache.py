"""Latin-script online ink from UNIPEN train_r01_v07 and PluColl into the sharded cache (2026-11-14).

Sources (data/raw, kept complete):
- UNIPEN train_r01_v07 (Zenodo 1195803): 52 sources, isolated characters (cat. 1a-2), words
  (6, 7) and free text (8), mostly English plus German place names. Conditions of use: research
  use free; commercial use of the data itself (coordinates, text) prohibited, but "the usage of
  UNIPEN data for the training of commercial handwriting recognition systems is allowed", with
  the UNIPEN logo in the product documentation and no reference to writer identities.
  -> usable for the open model under those conditions (see docs/data-and-model-policy.md).
- PluColl (Zenodo 7894283, CC BY 4.0): 43 Dutch writers (NICI, 1994), English words, 100 Hz,
  .hwr files (x y pressure) with the word in the file name -> open track.

Category 3 (characters cut from words) and duplicates between categories (the same ink is listed
under 6 and 7, or 1x and 2) are skipped by keying on (ink file, components). BAD segments are
skipped. Free text (8) is often written over several lines; those lines are put side by side
(rows found from the vertical ink profile) so the model always sees one line, in reading order.
Split by writer: valid and test writers never occur in train.

Usage: python training/scripts/build_latin_ink_cache.py --unipen data/raw/unipen/x/unipen/CDROM/train_r01_v07 \
           --plucoll <dir with Plucoll-hwr-lbl/> --out data/cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import letter_height, normalize  # noqa: E402
from asterink_ml.unipen import InkFile, read_hwr  # noqa: E402

CATS = ("1a", "1b", "1c", "1d", "2", "6", "7", "8")
STEP = 0.15
MAX_POINTS = 1500


def split_of(writer: str, valid: float = 0.05, test: float = 0.08) -> str:
    h = int(hashlib.md5(writer.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "valid" if h < valid else "test" if h < valid + test else "train"


def rows_side_by_side(strokes: list[np.ndarray], n_words: int) -> list[np.ndarray]:
    """Multi-line ink -> one line: find rows from gaps in the vertical ink profile, then put the
    rows left to right (reading order). Returns the strokes unchanged for single-line ink."""
    h = letter_height(strokes)
    pts = np.concatenate(strokes)
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    if y1 - y0 < 1.8 * h:
        return strokes
    bins = max(int((y1 - y0) / (0.1 * h)), 1)
    hist, edges = np.histogram(pts[:, 1], bins=bins)
    gaps, start = [], None  # empty runs of the profile: (length in bins, middle)
    for i, e in enumerate((hist == 0).tolist() + [False]):
        if e and start is None:
            start = i
        elif not e and start is not None:
            gaps.append((i - start, edges[(start + i) // 2]))
            start = None
    gaps = [g for g in gaps if g[0] >= 2]  # at least 0.2 letter heights
    if not gaps:
        return strokes
    # Row gaps are the clearly largest ones; small gaps inside a row (e.g. under a capital's
    # crossbar) are dropped by keeping only gaps of at least half the largest.
    longest = max(g[0] for g in gaps)
    cuts = sorted(m for n, m in gaps if n >= 0.5 * longest)
    if len(cuts) + 1 > n_words:
        return strokes
    mids = [float(np.median(s[:, 1])) for s in strokes]
    rows = [[s for s, m in zip(strokes, mids) if lo <= m < hi]
            for lo, hi in zip([-np.inf] + cuts, cuts + [np.inf])]
    rows = [r for r in rows if r]
    out, x = [], 0.0
    for r in rows:
        p = np.concatenate(r)
        dx, dy = x - p[:, 0].min(), -np.median(p[:, 1])
        out += [s + np.array([dx, dy, 0.0]) for s in r]
        x = p[:, 0].max() + dx + 1.2 * h
    return out


def unipen_items(path: str):
    """All usable segments of one UNIPEN data file -> list of (meta, strokes)."""
    p = Path(path)
    data_root = Path(path)
    while data_root.name != "data":
        data_root = data_root.parent
    include = data_root.parent / "include"
    cat = Path(path).relative_to(data_root).parts[0]
    try:
        ink = InkFile(p, include)
    except Exception as e:  # noqa: BLE001
        return [], {type(e).__name__: 1}
    source = Path(path).relative_to(data_root).parts[1]
    writer = f"{source}/{ink.keywords.get('.WRITER_ID', p.stem)}"
    incs = [line.split(None, 1)[1].strip() for line in p.read_text(encoding="latin-1").splitlines()
            if line.startswith(".INCLUDE") and "/data/" in line]
    inkfile = incs[-1] if incs else p.name
    out, skipped = [], {}
    for level, comps, quality, label in ink.segments:
        label = re.sub(r"\s+", " ", label).strip()
        if "\\" in label:  # the LaTeX tokenizer reads a backslash as a command (a few symbols only)
            skipped["backslash"] = skipped.get("backslash", 0) + 1
            continue
        if quality == "BAD" or not label or not comps:
            skipped["bad_or_empty"] = skipped.get("bad_or_empty", 0) + 1
            continue
        strokes = ink.strokes_of(comps)
        if not strokes:
            skipped["no_ink"] = skipped.get("no_ink", 0) + 1
            continue
        if cat == "8":
            strokes = rows_side_by_side(strokes, len(label.split()))
            pts, h = np.concatenate(strokes), letter_height(strokes)
            if pts[:, 1].max() - pts[:, 1].min() > 2.6 * h:  # rows not resolved: drop, not guess
                skipped["multirow"] = skipped.get("multirow", 0) + 1
                continue
        key = f"{inkfile}:{comps[0]}-{comps[-1]}"
        out.append(({"key": key, "label": label, "writer": writer, "source": source, "cat": cat,
                     "level": level}, strokes))
    return out, skipped


def to_item(meta, strokes):
    feats, stroke = normalize(strokes, STEP)
    if len(feats) < 4 or len(feats) > MAX_POINTS:
        return None
    return meta, feats, stroke


def build_unipen(root: Path, workers: int):
    files = [str(f) for c in CATS for f in sorted((root / "data" / c).rglob("*.dat"))]
    seen, items, skipped = set(), [], {}
    with ProcessPoolExecutor(workers) as ex:
        for res, sk in ex.map(unipen_items, files, chunksize=8):
            for k, v in sk.items():
                skipped[k] = skipped.get(k, 0) + v
            for meta, strokes in res:
                if meta["key"] in seen:
                    skipped["duplicate"] = skipped.get("duplicate", 0) + 1
                    continue
                seen.add(meta["key"])
                items.append((meta, strokes))
    return items, skipped


def plucoll_one(path: str):
    p = Path(path)
    m = re.match(r"(.+?)-(set\d+|test)-(\d+)-(.+)\.hwr$", p.name)
    if not m:
        return None
    strokes = [s * np.array([1.0, -1.0, 1.0]) for s in read_hwr(p)]  # y up, as in UNIPEN
    if not strokes:
        return None
    return {"key": p.name, "label": m.group(4), "writer": f"plucoll/{m.group(1)}", "source": "plucoll",
            "cat": "word", "level": "WORD"}, strokes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unipen", required=True)
    ap.add_argument("--plucoll", required=True, help="directory holding Plucoll-hwr-lbl/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    u_items, u_skipped = build_unipen(Path(a.unipen), a.workers)
    hwr = sorted(str(f) for f in Path(a.plucoll).rglob("*.hwr"))
    with ProcessPoolExecutor(a.workers) as ex:
        p_items = [r for r in ex.map(plucoll_one, hwr, chunksize=64) if r]
    for name, items, lic in (("unipen", u_items, "UNIPEN conditions of use: commercial training allowed with logo, data not redistributable"),
                             ("plucoll", p_items, "CC BY 4.0 (Schomaker, NICI 1994; Zenodo 7894283)")):
        with ProcessPoolExecutor(a.workers) as ex:
            built = list(ex.map(to_item, [m for m, _ in items], [s for _, s in items], chunksize=64))
        built = [b for b in built if b]
        split = {"train": [], "valid": [], "test": []}
        for i, b in enumerate(built):
            b[0]["id"] = f"{name}-{i}"
            split[split_of(b[0]["writer"])].append(b)
        train_text = {m["label"] for m, _, _ in split["train"]}
        for s in ("valid", "test"):
            for m, _, _ in split[s]:
                m["seen_text"] = m["label"] in train_text
        for s, its in split.items():
            for k in range(0, max(len(its), 1), 20000):
                write_shard(out / name / s, k // 20000, its[k:k + 20000])
        info = {"samples": {k: len(v) for k, v in split.items()},
                "writers": {k: len({m["writer"] for m, _, _ in v}) for k, v in split.items()},
                "unseen_text": {k: sum(not m["seen_text"] for m, _, _ in split[k]) for k in ("valid", "test")},
                "by_cat": {c: sum(m["cat"] == c for m, _, _ in built) for c in sorted({m["cat"] for m, _, _ in built})},
                "dropped_length": len(items) - len(built),
                "skipped": u_skipped if name == "unipen" else {},
                "chars": "".join(sorted({c for m, _, _ in built for c in m["label"]})),
                "license": lic}
        (out / name / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(name, json.dumps(info))


if __name__ == "__main__":
    main()
