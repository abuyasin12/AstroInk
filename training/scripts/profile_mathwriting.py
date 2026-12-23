"""Profile MathWriting-2024: labels, tokens, ink geometry and split overlap.

Usage (from repository root):
    python -I training/scripts/profile_mathwriting.py [MW_DIR] [OUT_JSON] [--synthetic-sample N]
Read-only. Uses at most 4 worker processes (16 GB laptop: more makes Windows grow its page file).
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from asterink_ml.inkml import read_inkml  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def one(path: str) -> dict:
    ink = read_inkml(path)
    pts = np.concatenate(ink.strokes) if ink.strokes else np.zeros((0, 3))
    h = float(np.ptp(pts[:, 1])) if len(pts) else 0.0
    w = float(np.ptp(pts[:, 0])) if len(pts) else 0.0
    dur = float(np.nanmax(pts[:, 2]) - np.nanmin(pts[:, 2])) if len(pts) else 0.0
    dts = np.concatenate([np.diff(s[:, 2]) for s in ink.strokes if len(s) > 1] or [np.zeros(0)])
    return {
        "label": ink.label or "",
        "method": ink.annotations.get("labelCreationMethod", ""),
        "strokes": len(ink.strokes),
        "points": int(len(pts)),
        "w": w, "h": h, "dur": dur,
        "dt_med": float(np.median(dts)) if len(dts) else float("nan"),
    }


def q(v):
    v = np.asarray([x for x in v if x == x], dtype=float)
    if not len(v):
        return None
    return {k: round(float(np.percentile(v, p)), 2) for k, p in
            (("min", 0), ("p05", 5), ("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mw = Path(args[0]) if args else ROOT / "data" / "raw" / "mathwriting-2024"
    out = Path(args[1]) if len(args) > 1 else ROOT / "analysis" / "mathwriting" / "profile.json"
    nsyn = 40000
    if "--synthetic-sample" in sys.argv:
        nsyn = int(sys.argv[sys.argv.index("--synthetic-sample") + 1])

    report: dict = {}
    labels: dict[str, list[str]] = {}
    rng = random.Random(0)
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        for split in ("train", "valid", "test", "synthetic", "symbols"):
            files = sorted(str(p) for p in (mw / split).glob("*.inkml"))
            total = len(files)
            if split == "synthetic" and nsyn < total:
                files = rng.sample(files, nsyn)
            rows = list(ex.map(one, files, chunksize=256))
            labs = [r["label"] for r in rows]
            labels[split] = labs
            toks = [tokenize(l) for l in labs]
            tok_count = Counter(t for ts in toks for t in ts)
            report[split] = {
                "files": total, "profiled": len(rows),
                "unique_labels": len(set(labs)),
                "label_creation": dict(Counter(r["method"] for r in rows)),
                "tokens_per_label": q([len(t) for t in toks]),
                "vocab_size": len(tok_count),
                "top_tokens": tok_count.most_common(40),
                "strokes": q([r["strokes"] for r in rows]),
                "points": q([r["points"] for r in rows]),
                "width": q([r["w"] for r in rows]),
                "height": q([r["h"] for r in rows]),
                "duration_ms": q([r["dur"] for r in rows]),
                "median_dt_ms": q([r["dt_med"] for r in rows]),
                "_vocab": tok_count,
            }
            print(split, total, flush=True)

    train_vocab = report["train"]["_vocab"] + report["synthetic"]["_vocab"] + report["symbols"]["_vocab"]
    train_labels = set(labels["train"]) | set(labels["synthetic"])
    for split in ("valid", "test"):
        v = report[split]["_vocab"]
        unseen = {t: c for t, c in v.items() if t not in train_vocab}
        labs = labels[split]
        report[split]["tokens_unseen_in_training"] = unseen
        report[split]["labels_also_in_train_or_synth_sample"] = round(
            sum(l in train_labels for l in labs) / len(labs), 4)
        report[split]["labels_also_in_human_train"] = round(
            sum(l in set(labels["train"]) for l in labs) / len(labs), 4)
    for split in report:
        report[split].pop("_vocab", None)
    report["notes"] = {
        "synthetic_profiled_is_random_sample": nsyn,
        "label": "normalizedLabel, or label when missing (symbols)",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
