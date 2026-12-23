"""Synthetic hand-written formulas from open symbol samples and typeset boxes (B14).

Input: a label, its per-token boxes (tools/layout/layout.mjs, y downward) and the open
symbol bank (training/scripts/build_symbol_bank.py). Every visible token gets a real
hand-written sample of that token (from the bank's *train* split only), fitted into its
box. Tokens without samples are composed from real parts (symbolmap.COMPOSITES), e.g.
"=" from two hand-written minus signs. Symbols are written in label order, with realistic
pauses, so stroke order resembles human writing (left to right, numerator before
denominator).
"""
from __future__ import annotations

import difflib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .symbolmap import COMPOSITES
from .tokens import tokenize

SYNTACTIC = {"{", "}", "^", "_", " ", "&", "\\\\", "\\begin{matrix}", "\\end{matrix}"}
STRETCH = {"(", ")", "[", "]", "\\{", "\\}", "|", "\\|", "\\int", "\\oint", "\\iint", "\\sqrt",
           "\\langle", "\\rangle", "\\lfloor", "\\rfloor", "\\lceil", "\\rceil"}


class SymbolBank:
    def __init__(self, directory: str | Path, split: str = "train"):
        d = Path(directory)
        z = np.load(d / "bank.npz")
        self.points, self.so, self.sa = z["points"], z["stroke_offsets"], z["sample_offsets"]
        meta = json.loads((d / "bank_meta.json").read_text(encoding="utf-8"))
        self.by_token: dict[str, list[int]] = defaultdict(list)
        for i, (tok, _src, _writer, sp) in enumerate(meta):
            if sp == split:
                self.by_token[tok].append(i)

    def has(self, token: str) -> bool:
        return bool(self.by_token.get(token))

    def sample(self, token: str, rng: random.Random) -> list[np.ndarray]:
        i = rng.choice(self.by_token[token])
        return [self.points[self.so[k]:self.so[k + 1]].astype(np.float64)
                for k in range(self.sa[i], self.sa[i + 1])]


def _bbox(strokes):
    p = np.concatenate(strokes)
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()


def _fit(strokes, box, rng, stretch: bool):
    """Scale/translate strokes into box (x0, y0, x1, y1). Keeps aspect unless stretch."""
    x0, y0, x1, y1 = _bbox(strokes)
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    bw, bh = max(box[2] - box[0], 1e-6), max(box[3] - box[1], 1e-6)
    if stretch:
        sx, sy = bw / w, bh / h
    else:  # flat symbols (-) match the box width, thin ones (1, |) the height, others fit inside
        sx = sy = bw / w if w / h > 3 else bh / h if h / w > 3 else min(bw / w, bh / h)
    j = rng.uniform(0.9, 1.1)
    sx, sy = sx * j, sy * j
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dx, dy = rng.gauss(0, 0.05) * bw, rng.gauss(0, 0.05) * bh
    out = []
    for s in strokes:
        s = s.copy()
        s[:, 0] = (s[:, 0] - (x0 + x1) / 2) * sx + cx + dx
        s[:, 1] = (s[:, 1] - (y0 + y1) / 2) * sy + cy + dy
        out.append(s)
    return out


def _bar(bank, rng, box, part="-"):
    """A horizontal hand-written stroke (from a real sample of `part`) across the box."""
    strokes = bank.sample(part, rng)
    x0, y0, x1, y1 = _bbox(strokes)
    w = max(x1 - x0, 1e-6)
    bw = box[2] - box[0]
    sx = bw / w * rng.uniform(0.92, 1.05)
    cy = (box[1] + box[3]) / 2
    out = []
    for s in strokes:
        s = s.copy()
        s[:, 0] = (s[:, 0] - x0) * sx + box[0] + rng.gauss(0, 0.02) * bw
        s[:, 1] = (s[:, 1] - (y0 + y1) / 2) * sx * 0.6 + cy
        out.append(s)
    return out


# Tokens that are written as a dot. Source samples are height-normalised, which blows a
# 0.3 mm tap up to a dash (a "." then looks like ","), so they get their natural size:
# a few percent of an em, centred in the box. MathJax units: 1000 = 1 em.
DOTS = {".", "\\cdot", "\\dot"}


def _dot(strokes, box, rng):
    x0, y0, x1, y1 = _bbox(strokes)
    ext = max(x1 - x0, y1 - y0, 1e-6)
    s = rng.uniform(25, 70) / ext
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    out = []
    for st in strokes:
        st = st.copy()
        st[:, 0] = (st[:, 0] - (x0 + x1) / 2) * s + cx
        st[:, 1] = (st[:, 1] - (y0 + y1) / 2) * s + cy
        out.append(st)
    return out


def render_token(token: str, box, bank: SymbolBank, rng: random.Random) -> list[np.ndarray] | None:
    if token in DOTS:
        src = token if bank.has(token) and token != "\\dot" else "."
        return _dot(bank.sample(src, rng), box, rng)
    if bank.has(token):
        return _fit(bank.sample(token, rng), box, rng, stretch=token in STRETCH)
    recipe = COMPOSITES.get(token)
    if recipe is None:
        return None
    kind = recipe[0]
    h = box[3] - box[1]
    if kind == "bar":
        return _bar(bank, rng, box, recipe[1])
    if kind == "stack":  # "=": two bars at roughly 1/4 and 3/4 of the box height
        top = (box[0], box[1], box[2], box[1] + 0.3 * h)
        bot = (box[0], box[3] - 0.3 * h, box[2], box[3])
        return _bar(bank, rng, top, recipe[1]) + _bar(bank, rng, bot, recipe[2])
    if kind == "accent":
        return _fit(bank.sample(recipe[1], rng), box, rng, stretch=False) if bank.has(recipe[1]) else None
    if kind == "overlay":  # e.g. \ne = "=" plus "/"
        a = render_token(recipe[1], box, bank, rng) or []
        b = _fit(bank.sample(recipe[2], rng), box, rng, stretch=True) if bank.has(recipe[2]) else []
        return a + b
    return None


def writing_order(label: str, boxes: list[dict]) -> list[dict]:
    """Reorder boxes to follow the label's token order (the usual human writing order)."""
    visual = [t for t in tokenize(label) if t not in SYNTACTIC]
    toks = [b["token"] for b in boxes]
    sm = difflib.SequenceMatcher(a=visual, b=toks, autojunk=False)
    order, used = [], set()
    for a0, b0, size in sm.get_matching_blocks():
        for k in range(size):
            order.append(b0 + k); used.add(b0 + k)
    order += [k for k in range(len(boxes)) if k not in used]
    return [boxes[k] for k in order]


def synthesize(label: str, boxes: list[dict], bank: SymbolBank, rng: random.Random):
    """Returns a list of strokes [(n, 3) x, y, t] or None if a token cannot be rendered."""
    strokes, t = [], 0.0
    for b in writing_order(label, boxes):
        box = (b["xMin"], b["yMin"], b["xMax"], b["yMax"])
        part = render_token(b["token"], box, bank, rng)
        if part is None:
            return None
        t += rng.uniform(150, 450)  # pause before the next symbol
        for s in part:
            s = s.copy()
            st = s[:, 2] - s[0, 2]
            if not np.isfinite(st).all() or st.max() <= 0:
                st = np.arange(len(s)) * 10.0
            s[:, 2] = t + st
            t = s[-1, 2] + rng.uniform(60, 200)  # pen-up between strokes
            strokes.append(s)
    return strokes
