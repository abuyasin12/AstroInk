"""Experiment for the overschrijf-tool (asterink_ml/retrace.py), 2026-11-14.

Takes an ink cache split, draws every sample as an image (as a scan would show it) and traces it
back to ink with the tool, then writes a cache split with the same ids and labels. Training on the
traced copy and testing on the real ink measures what the tool loses, without needing new data:
    python training/scripts/build_retrace_cache.py --src data/cache/unipen/train --out data/cache/unipen_rt/train
Per sample the "scan" varies: the line 70-110 px high, pen width 2.5-5 px.
The traced ink is derived from the source data and keeps its licence.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402
from asterink_ml.retrace import render, retrace  # noqa: E402

STEP = 0.15


def job(args):
    stem, lo, hi, rtl, seed = args
    F = np.load(stem + ".feats.npy", mmap_mode="r")
    S = np.load(stem + ".stroke.npy", mmap_mode="r")
    O = np.load(stem + ".offsets.npy")
    metas = [json.loads(x) for x in open(stem + ".meta.jsonl", encoding="utf-8")]
    rng = random.Random(seed)
    out, failed = [], 0
    for i in range(lo, min(hi, len(metas))):
        m = metas[i]
        f = np.asarray(F[O[i]:O[i + 1]], np.float64)
        s = np.asarray(S[O[i]:O[i + 1]])
        strokes = [f[s == k, :2] for k in np.unique(s)]
        # Scan-like scale: the whole line 70-110 px high, a 2.5-5 px pen (a ballpoint at 300 dpi).
        # Not per "letter height": for ink written in one stroke that is the whole word, and the
        # word came out tiny with closed-up humps (first run, 2026-11-14).
        height = max(float(np.ptp(f[:, 1])), 0.3)
        ppu = rng.uniform(70, 110) / height
        try:
            traced = retrace(render(strokes, px_per_unit=ppu, width=rng.uniform(2.5, 5.0)), rtl=rtl,
                             speed=0.15)
            feats, sid = normalize(traced, STEP)
        except Exception:  # noqa: BLE001 - count, keep the real sample out
            failed += 1
            continue
        if len(feats) < 4 or len(feats) > 1500:
            failed += 1
            continue
        out.append((dict(m, retraced=True), feats, sid))
    return out, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rtl", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    stems = sorted(str(p)[: -len(".meta.jsonl")] for p in Path(a.src).glob("*.meta.jsonl"))
    items, failed = [], 0
    jobs = []
    for s in stems:
        n = len(np.load(s + ".offsets.npy")) - 1
        jobs += [(s, lo, lo + 500, a.rtl, len(jobs)) for lo in range(0, n, 500)]
    with ProcessPoolExecutor(a.workers) as ex:
        for res, fl in ex.map(job, jobs):
            items += res
            failed += fl
    out = Path(a.out)
    for k in range(0, max(len(items), 1), 20000):
        write_shard(out, k // 20000, items[k:k + 20000])
    info = {"src": a.src, "samples": len(items), "failed": failed}
    (out / "info.json").write_text(json.dumps(info), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
