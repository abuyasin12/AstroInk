"""Build the open symbol bank from HWRT, Detexify and UJI Pen Characters v2.

Every sample is mapped to a MathWriting token (asterink_ml.symbolmap), normalised to its own
height (y in [0, 1], x from 0, aspect kept), resampled, and assigned to a writer-independent
split:
  - HWRT: real writers (user_id != the bulk Detexify-import id) split by a hash of user_id;
          the bulk import is split by sample hash.
  - Detexify: samples that are shape-identical to an HWRT sample are dropped (HWRT keeps the
          copy, with its writer id); the rest is split by sample hash (no writer ids).
  - UJI v2: its own writer split (trn / tst).
Output: data/cache/symbols/bank.npz + bank_meta.json (ignored by git) and
        analysis/symbols/bank_summary.json (committed).

Usage (from repository root): python -I training/scripts/build_symbol_bank.py
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.symbolmap import to_mw_token  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

RAW = ROOT / "data" / "raw"
csv.field_size_limit(10**9)
TEST_FRACTION = 0.1


def shape_key(strokes) -> str:
    pts = [(p[0], p[1]) for s in strokes for p in s]
    x0 = min(p[0] for p in pts); y0 = min(p[1] for p in pts)
    norm = tuple(tuple((round(p[0] - x0), round(p[1] - y0)) for p in s) for s in strokes)
    return hashlib.md5(repr(norm).encode()).hexdigest()


def frac_hash(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def normalise(strokes, n_max: int = 96) -> list[np.ndarray]:
    """Scale to height 1 (or width 1 for flat symbols), start at x=0,y=0; light resampling."""
    arr = [np.asarray(s, dtype=np.float64) for s in strokes if len(s)]
    allp = np.concatenate(arr)
    x0, y0 = allp[:, 0].min(), allp[:, 1].min()
    h, w = np.ptp(allp[:, 1]), np.ptp(allp[:, 0])
    scale = max(h, w * 0.25, 1e-6)  # flat symbols (-, bars) are scaled on a quarter of their width
    t0 = allp[:, 2].min()
    out = []
    total = sum(len(s) for s in arr)
    keep_every = max(1, int(np.ceil(total / n_max)))
    for s in arr:
        idx = np.unique(np.r_[np.arange(0, len(s), keep_every), len(s) - 1])
        s = s[idx]
        out.append(np.stack([(s[:, 0] - x0) / scale, (s[:, 1] - y0) / scale, s[:, 2] - t0], 1))
    return out


def main() -> None:
    mw_tokens = {t for m in CachedSplit(ROOT / "data/cache/mathwriting/train").meta for t in tokenize(m["label"])}
    samples = []  # (token, source, writer, split, strokes)
    dropped = Counter()

    # HWRT ----------------------------------------------------------------------------------
    syms = {}
    with open(RAW / "hwrt/symbols.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";", quotechar="'"):
            syms[r["symbol_id"]] = r["latex"]
    hwrt_keys = set()
    rows = []
    for part in ("train", "test"):
        with open(RAW / f"hwrt/{part}-data.csv", encoding="utf-8") as f:
            rd = csv.reader(f, delimiter=";", quotechar="'"); next(rd)
            for sid, uid, data, _agent in rd:
                strokes = [[(p["x"], p["y"], p["time"]) for p in s] for s in json.loads(data)]
                strokes = [s for s in strokes if s]
                if not strokes:
                    continue
                hwrt_keys.add(shape_key(strokes))
                rows.append((syms[sid], uid, strokes))
    bulk_uid = Counter(uid for _, uid, _ in rows).most_common(1)[0][0]
    for label, uid, strokes in rows:
        tok = to_mw_token(label, mw_tokens)
        if tok is None:
            dropped["hwrt:" + label] += 1; continue
        key = shape_key(strokes) if uid == bulk_uid else uid
        split = "test" if frac_hash("hwrt" + key) < TEST_FRACTION else "train"
        writer = "hwrt-bulk" if uid == bulk_uid else f"hwrt-{uid}"
        samples.append((tok, "hwrt", writer, split, strokes))
    print("hwrt", len(rows), flush=True)

    # Detexify ------------------------------------------------------------------------------
    dsyms = {s["id"]: s for s in json.load(open(RAW / "detexify/symbols.json", encoding="utf-8"))}
    n_dx = dup = 0
    with gzip.open(RAW / "detexify/detexify.sql.gz", "rt", encoding="utf-8") as f:
        copy = False
        for line in f:
            if line.startswith("COPY samples"):
                copy = True; continue
            if not copy:
                continue
            if line.startswith("\\."):
                break
            _id, key, data = line.rstrip("\n").split("\t")
            strokes = [[tuple(p) for p in s] for s in json.loads(data.replace("\\\\", "\\")) if s]
            if not strokes:
                continue
            n_dx += 1
            k = shape_key(strokes)
            if k in hwrt_keys:
                dup += 1; continue
            tok = to_mw_token(dsyms.get(key, {}).get("command", ""), mw_tokens)
            if tok is None:
                dropped["detexify:" + dsyms.get(key, {}).get("command", key)] += 1; continue
            split = "test" if frac_hash("dx" + k) < TEST_FRACTION else "train"
            samples.append((tok, "detexify", "detexify", split, strokes))
    print("detexify", n_dx, "duplicates of hwrt", dup, flush=True)

    # UJI v2 --------------------------------------------------------------------------------
    txt = (RAW / "uji-pen-v2/ujipenchars2.txt").read_text(encoding="latin-1")
    for m in re.finditer(r"^WORD (\S+) (\S+)\n((?:  .*\n?)+)", txt, re.M):
        ch, wid, body = m.groups()
        tok = to_mw_token(ch, mw_tokens)
        if tok is None:
            dropped["uji:" + ch] += 1; continue
        strokes = []
        for pl in re.findall(r"POINTS \d+ # ([\d ]+)", body):
            v = list(map(int, pl.split()))
            strokes.append([(x, y, 10.0 * i) for i, (x, y) in enumerate(zip(v[0::2], v[1::2]))])  # no timing in UJI
        writer = wid.rsplit("-", 1)[0]
        samples.append((tok, "uji2", writer, "test" if writer.startswith("tst") else "train", strokes))

    # write ---------------------------------------------------------------------------------
    pts, offsets, stroke_off, meta = [], [0], [0], []
    for tok, src, writer, split, strokes in samples:
        norm = normalise(strokes)
        for s in norm:
            pts.append(s); stroke_off.append(stroke_off[-1] + len(s))
        offsets.append(offsets[-1] + len(norm))
        meta.append([tok, src, writer, split])
    out = ROOT / "data/cache/symbols"; out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "bank.npz", points=np.concatenate(pts).astype(np.float32),
             stroke_offsets=np.asarray(stroke_off, np.int64), sample_offsets=np.asarray(offsets, np.int64))
    (out / "bank_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    per_tok = defaultdict(Counter)
    for tok, src, _w, split, _s in samples:
        per_tok[tok][f"{src}:{split}"] += 1
    summary = {
        "samples": len(samples), "tokens": len(per_tok),
        "by_source": Counter(s for _, s, *_ in samples), "by_split": Counter(sp for *_, sp, _ in samples),
        "detexify_duplicates_of_hwrt_dropped": dup,
        "per_token": {t: dict(c) for t, c in sorted(per_tok.items())},
        "dropped_labels_top": dropped.most_common(60),
        "mw_tokens_without_samples": sorted(t for t in mw_tokens if t not in per_tok),
    }
    dest = ROOT / "analysis/symbols/bank_summary.json"; dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("samples", "tokens", "by_source", "by_split",
                                              "detexify_duplicates_of_hwrt_dropped")}, ensure_ascii=False))
    print("tokens without samples:", summary["mw_tokens_without_samples"])


if __name__ == "__main__":
    main()
