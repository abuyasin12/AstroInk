"""New English lines from BRUSH letters: cut every character out of its writer's ink, then write
unseen words with that writer's letters (nc track; BRUSH is non-commercial research only).

Why: BRUSH has only 488 common words + rare words, so models learn the words by heart (test lines
with unseen text: 8.7% CER against 1.5% for seen text, report 2026-11-13). Composing new words
from a writer's own letters gives the model new letter sequences in a consistent hand.

Usage (on the pod):
    python training/scripts/build_brush_synth.py --src /root/brush/BRUSH --text words.txt \
        --writers data/cache/brush/info.json --out data/cache/brush/synth --n 60000
Only train writers are used (the valid/test writers listed in info.json are skipped). The
per-point character labels of BRUSH say which points belong to which letter; strokes of one
letter that are not contiguous (the dot of an i) stay with that letter. Letters are placed left to
right with the writer's own median gap; a letter keeps its own vertical position (all lines of a
writer were written at the same scale). Joins between letters are broken (printed style).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402
from build_brush_cache import MS_PER_POINT, SafeUnpickler  # noqa: E402


def letters_of(path: Path):
    """[(char, [(n,3) stroke arrays in absolute coords]), ...] and the gaps between letters."""
    import io
    sentence, drawing, label = SafeUnpickler(io.BytesIO(path.read_bytes())).load()
    d = np.asarray(drawing, dtype=np.float64)
    lab = np.asarray(label).argmax(1)
    pen_up = d[:, 2] > 0.5
    out, boxes = [], []
    for j, ch in enumerate(sentence):
        if ch == " ":
            continue
        idx = np.flatnonzero(lab == j)
        if len(idx) < 2:
            continue
        strokes, cur = [], [idx[0]]
        for a, b in zip(idx[:-1], idx[1:]):
            if b != a + 1 or pen_up[a]:
                strokes.append(d[cur, :2]); cur = []
            cur.append(b)
        strokes.append(d[cur, :2])
        strokes = [s for s in strokes if len(s) >= 1]
        pts = np.concatenate(strokes)
        out.append((ch, strokes))
        boxes.append((pts[:, 0].min(), pts[:, 0].max()))
    gaps = [b[0] - a[1] for a, b in zip(boxes[:-1], boxes[1:])]
    return out, gaps


def writer_alphabet(wdir: Path):
    alpha, gaps, widths = defaultdict(list), [], []
    for f in sorted(wdir.iterdir()):
        if not f.is_file() or "resample" in f.name:
            continue
        try:
            ls, g = letters_of(f)
        except Exception:  # noqa: BLE001
            continue
        for ch, strokes in ls:
            alpha[ch].append(strokes)
            pts = np.concatenate(strokes)
            widths.append(pts[:, 0].max() - pts[:, 0].min())
        gaps += g
    gap = float(np.median(gaps)) if gaps else 2.0
    return wdir.name, dict(alpha), gap, float(np.median(widths)) if widths else 10.0


WRITERS: list = []


def _init(writers):
    global WRITERS
    WRITERS = writers


def compose(args):
    k, w, text, seed = args
    writer, alpha, gap, width = WRITERS[w]
    rng = random.Random(seed)
    x, strokes = 0.0, []
    for ch in text:
        if ch == " ":
            x += width * rng.uniform(0.8, 1.4)
            continue
        inst = rng.choice(alpha[ch])
        x0 = min(s[:, 0].min() for s in inst)
        for s in inst:
            strokes.append(np.stack([s[:, 0] - x0 + x, s[:, 1]], axis=1))
        x = max(st[:, 0].max() for st in strokes) + max(gap, 0.0) * rng.uniform(0.7, 1.3)
    t0, timed = 0.0, []
    for s in strokes:  # 10 ms per point as in BRUSH, plus a pause between strokes
        t = t0 + np.arange(len(s)) * MS_PER_POINT
        timed.append(np.concatenate([s, t[:, None]], axis=1))
        t0 = t[-1] + rng.uniform(80, 250)
    feats, stroke = normalize(timed, 0.15)
    return {"id": f"brush-synth-{k}", "label": text, "writer": writer}, feats, stroke


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--text", required=True, help="plain text (public domain) to take words from")
    ap.add_argument("--writers", required=True, help="info.json of the brush cache (held-out writers)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    info = json.loads(Path(a.writers).read_text())
    held = set(info["writers"]["valid"]) | set(info["writers"]["test"])
    dirs = [d for d in Path(a.src).iterdir() if d.is_dir() and d.name not in held]
    with ProcessPoolExecutor(a.workers) as ex:
        writers = [w for w in ex.map(writer_alphabet, dirs) if w[1]]
    words = re.findall(r"[A-Za-z][A-Za-z']*[A-Za-z]|[A-Za-z]", Path(a.text).read_text(encoding="utf-8", errors="ignore"))
    rng = random.Random(0)
    jobs = []
    for k in range(a.n):
        w = rng.randrange(len(writers))
        name, alpha, gap, width = writers[w]
        for _ in range(20):
            n_words = rng.choice([1, 2, 2, 2, 3])
            i = rng.randrange(len(words) - n_words)
            text = " ".join(words[i:i + n_words])
            if rng.random() < 0.1:
                text = text.capitalize()
            if rng.random() < 0.1:
                text += rng.choice(".,!?;:")
            if all(c == " " or c in alpha for c in text) and len(text) <= 40:
                jobs.append((k, w, text, k))
                break
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(writers,)) as ex:
        items = list(ex.map(compose, jobs, chunksize=256))
    out = Path(a.out)
    for s in range(0, len(items), 20000):
        write_shard(out, s // 20000, items[s:s + 20000])
    meta = {"writers": len(writers), "samples": len(items), "text": a.text,
            "license": "derived from BRUSH (non-commercial research only); words from a public-domain text"}
    (out / "info.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
