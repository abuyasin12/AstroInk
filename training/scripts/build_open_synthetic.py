"""Build open-track synthetic formulas (B14): school-math labels -> MathJax boxes ->
open hand-written symbols -> cache split.

Usage (from repository root):
    python -I training/scripts/build_open_synthetic.py --n 200000 --seed 1 --out open/synthetic-v1
    python -I training/scripts/build_open_synthetic.py --n 12 --preview DIR   # PNG previews only
Requires node + tools/layout (npm install there) and data/cache/symbols (build_symbol_bank.py).
PNG previews additionally require Pillow (pip install Pillow).
The generator seed must differ from the test-set prompt seed (2026) so no test prompt
is used for training; exact label overlap with the prompts is removed as well.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import CachedSplit, write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402
from asterink_ml.schoolmath import generate  # noqa: E402
from asterink_ml.synth import SymbolBank, synthesize  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

SHARD = 20000


def token_list() -> Path:
    path = ROOT / "analysis" / "mathwriting" / "tokens.json"
    if not path.exists():
        toks = sorted({t for m in CachedSplit(ROOT / "data/cache/mathwriting/train").meta for t in tokenize(m["label"])})
        path.write_text(json.dumps(toks, ensure_ascii=False, indent=0), encoding="utf-8")
    return path


def layout(labels: list[tuple[str, str]]) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.jsonl"
        src.write_text("".join(json.dumps({"id": i, "latex": l}) + "\n" for i, l in labels), encoding="utf-8")
        with open(src, encoding="utf-8") as fin:
            res = subprocess.run(["node", str(ROOT / "tools/layout/layout.mjs"), str(token_list())],
                                 stdin=fin, capture_output=True, text=True, encoding="utf-8", check=True)
    return [json.loads(l) for l in res.stdout.splitlines() if l.strip()]


def preview(strokes, label: str, path: Path) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    p = np.concatenate(strokes)
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    w, h = np.ptp(p[:, 0]) + 1, np.ptp(p[:, 1]) + 1
    s = 600 / max(w, h * 3)
    W, H = int(w * s + 20), int(h * s + 20)
    supersample = 4
    image = Image.new("L", (W * supersample, H * supersample), 255)
    draw = ImageDraw.Draw(image)
    radius = supersample  # two-pixel pen, with round caps and visible single-point strokes
    for st in strokes:
        pts = [((x - x0) * s * supersample + 10 * supersample,
                (y - y0) * s * supersample + 10 * supersample) for x, y, _ in st]
        if not pts:
            continue
        if len(pts) > 1:
            draw.line(pts, fill=0, width=2 * supersample, joint="curve")
        for x, y in (pts[0], pts[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=0)
    image.resize((W, H), Image.Resampling.LANCZOS).save(path)
    path.with_suffix(".txt").write_text(label, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variants", type=int, default=2, help="hand-written renderings per label")
    ap.add_argument("--out", default="open/synthetic-v1")
    ap.add_argument("--preview")
    a = ap.parse_args()
    if a.seed == 2026:
        sys.exit("seed 2026 is reserved for the school-math test prompts")

    prompts = {json.loads(l)["latex"] for l in open(ROOT / "analysis/schoolmath/prompts_v1.jsonl", encoding="utf-8")}
    exprs = [e for e in generate(a.n, a.seed) if e.latex not in prompts]
    bank = SymbolBank(ROOT / "data/cache/symbols", split="train")
    rng = random.Random(a.seed)
    stats = Counter()
    items, shard = [], 0
    for k in range(0, len(exprs), 5000):
        chunk = exprs[k:k + 5000]
        laid = layout([(str(k + j), e.latex) for j, e in enumerate(chunk)])
        for e, lay in zip(chunk, laid):
            if lay.get("error") or lay.get("unmapped"):
                stats["layout_error" if lay.get("error") else "unmapped_glyph"] += 1
                continue
            for v in range(a.variants):
                strokes = synthesize(e.latex, lay["boxes"], bank, rng)
                if strokes is None:
                    stats["no_symbol_sample"] += 1; continue
                if a.preview:
                    out = Path(a.preview); out.mkdir(parents=True, exist_ok=True)
                    preview(strokes, f"[{e.profile}] {e.latex}", out / f"synth_{k + len(items):04d}.png")
                feats, stroke = normalize(strokes)
                items.append(({"id": f"os1-{lay['id']}-{v}", "label": e.latex, "profile": e.profile,
                               "category": e.category}, feats, stroke))
                stats["ok"] += 1
                if len(items) == SHARD and not a.preview:
                    write_shard(ROOT / "data/cache" / a.out, shard, items); shard += 1; items = []
        print(dict(stats), flush=True)
    if items and not a.preview:
        write_shard(ROOT / "data/cache" / a.out, shard, items)
    print("done", dict(stats))


if __name__ == "__main__":
    main()
