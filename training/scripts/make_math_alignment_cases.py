"""Formulas with known strokes per symbol, to measure "aanwijzen" for math (eval_stroke_alignment.ts).

The school-math test prompts (analysis/schoolmath/prompts_v1.jsonl) are laid out (tools/layout) and
written with hand-written symbols from the open symbol bank's TEST split (HWRT, Detexify, UJI), like
build_open_synthetic.py, but every stroke keeps the index of its symbol (in writing order).
Output: runs/alignment/math_cases.jsonl (derived from the symbol data: not committed).

Usage (repository root): python -I training/scripts/make_math_alignment_cases.py [--n 300] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training/scripts"))

from asterink_ml.synth import SymbolBank, render_token, writing_order  # noqa: E402
from build_open_synthetic import layout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(ROOT / "analysis/schoolmath/prompts_v1.jsonl", encoding="utf-8")][: a.n]
    bank = SymbolBank(ROOT / "data/cache/symbols", split="test")
    rng = random.Random(a.seed)
    out = ROOT / "runs/alignment"; out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "math_cases.jsonl", "w", encoding="utf-8") as f:
        for p, lay in zip(prompts, layout([(p["id"], p["latex"]) for p in prompts])):
            if lay.get("error") or lay.get("unmapped"):
                continue
            strokes, owner, tokens, t, ok = [], [], [], 0.0, True
            for k, b in enumerate(writing_order(p["latex"], lay["boxes"])):
                part = render_token(b["token"], (b["xMin"], b["yMin"], b["xMax"], b["yMax"]), bank, rng)
                if part is None:
                    ok = False; break
                tokens.append(b["token"])
                for s in part:
                    pts = [{"x": round(float(x) * 100, 2), "y": round(float(y) * 100, 2), "t": round(t + 10 * i)} for i, (x, y, *_r) in enumerate(s)]
                    t += 10 * len(s) + 150
                    strokes.append({"id": f"s{len(strokes)}", "points": pts}); owner.append(k)
            if ok:
                f.write(json.dumps({"id": p["id"], "latex": p["latex"], "tokens": tokens, "strokes": strokes, "owner": owner}) + "\n")
                n += 1
    print("cases:", n)


if __name__ == "__main__":
    main()
