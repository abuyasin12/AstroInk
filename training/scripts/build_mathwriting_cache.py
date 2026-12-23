"""Preprocess MathWriting-2024 into the sharded cache (asterink_ml.cache) and write the
valid-unseen split (design decision B8).

Usage (from repository root):
    python -I training/scripts/build_mathwriting_cache.py [--splits train,valid,test,synthetic,symbols]
        [--step 0.15] [--workers 4]
Output: data/cache/mathwriting/<split>/ (ignored by git) and
        analysis/mathwriting/valid_unseen_ids.txt (committed: ids of valid inks whose label
        does not occur in train).
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.inkml import read_inkml  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402

SHARD = 20000


def load(path: str, step: float):
    ink = read_inkml(path)
    feats, stroke = normalize(ink.strokes, step)
    meta = {"id": ink.annotations.get("sampleId", Path(path).stem), "label": ink.label or "",
            "n_strokes": len(ink.strokes)}
    return meta, feats, stroke


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "raw" / "mathwriting-2024"))
    ap.add_argument("--out", default=str(ROOT / "data" / "cache" / "mathwriting"))
    ap.add_argument("--splits", default="train,valid,test,symbols,synthetic")
    ap.add_argument("--step", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    labels: dict[str, list[tuple[str, str]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for split in args.splits.split(","):
            files = sorted(str(p) for p in (src / split).glob("*.inkml"))
            for k in range(0, len(files), SHARD):
                items = list(ex.map(partial(load, step=args.step), files[k:k + SHARD], chunksize=128))
                write_shard(out / split, k // SHARD, items)
                labels.setdefault(split, []).extend((m["id"], m["label"]) for m, _, _ in items)
                print(f"{split}: {min(k + SHARD, len(files))}/{len(files)}", flush=True)

    if "train" in labels and "valid" in labels:
        train = {lab for _, lab in labels["train"]}
        unseen = [i for i, lab in labels["valid"] if lab not in train]
        dest = ROOT / "analysis" / "mathwriting" / "valid_unseen_ids.txt"
        dest.write_text("\n".join(unseen) + "\n", encoding="utf-8", newline="\n")
        print(f"valid-unseen: {len(unseen)} of {len(labels['valid'])} -> {dest}")


if __name__ == "__main__":
    main()
