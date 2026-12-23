"""Ink normalisation and point features (design decision B9).

Scale is normalised on the estimated *letter height* of the whole ink rather than on its
bounding box, so the size and position of a symbol stay informative: a fraction bar stays
long, a dot stays small, an exponent stays smaller than the base. Strokes are resampled by
arc length, so writing speed does not change the sequence; time is kept as a feature.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

FEATURES = ("x", "y", "dx", "dy", "stroke_start", "stroke_end", "log_dt")
N_FEATURES = len(FEATURES)


def letter_height(strokes: Sequence[np.ndarray]) -> float:
    """Robust estimate of the height of one ordinary symbol, in input units.

    Median of the per-stroke heights, ignoring strokes that are flat (bars, minus signs)
    or tiny (dots) relative to the tallest stroke. Falls back to the ink height.
    """
    heights = np.array([np.ptp(s[:, 1]) if len(s) else 0.0 for s in strokes])
    if not len(heights) or heights.max() <= 0:
        widths = [np.ptp(s[:, 0]) for s in strokes if len(s)]
        return float(max(widths, default=1.0)) or 1.0
    tall = heights[heights >= 0.15 * heights.max()]
    return float(np.median(tall)) if len(tall) else float(heights.max())


def _resample(stroke: np.ndarray, step: float) -> np.ndarray:
    """Resample one stroke (n, 3) at equal arc-length spacing `step`, keeping both ends."""
    if len(stroke) < 2:
        return stroke[:1].copy()
    seg = np.linalg.norm(np.diff(stroke[:, :2], axis=0), axis=1)
    keep = np.concatenate([[True], seg > 0])
    stroke, seg = stroke[keep], seg[seg > 0]
    if len(stroke) < 2:
        return stroke[:1].copy()
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    n = max(2, int(np.ceil(total / step)) + 1)
    targets = np.linspace(0.0, total, n)
    out = np.empty((n, 3))
    for k in range(3):
        out[:, k] = np.interp(targets, cum, stroke[:, k])
    return out


STEP = 0.15  # resampling step in letter heights (design decision B11); TS port uses the same


def normalize(strokes: Sequence[np.ndarray], step: float = STEP) -> tuple[np.ndarray, np.ndarray]:
    """Turn raw strokes [(n_i, 3) x, y, t] into point features.

    Returns:
        features: float32 (N, 7), see FEATURES. Units: letter heights.
        stroke_of_point: int32 (N,), index into `strokes` for every point (source link).
    """
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s)]
    if not strokes:
        return np.zeros((0, N_FEATURES), np.float32), np.zeros(0, np.int32)
    h = letter_height(strokes)
    allpts = np.concatenate(strokes)
    x0 = allpts[:, 0].min()
    y0 = float(np.median(allpts[:, 1]))
    rows, sid = [], []
    for i, s in enumerate(strokes):
        s = s.copy()
        s[:, 0] = (s[:, 0] - x0) / h
        s[:, 1] = (s[:, 1] - y0) / h
        if np.isnan(s[:, 2]).all():
            s[:, 2] = 0.0
        r = _resample(s, step)
        rows.append(r)
        sid.append(np.full(len(r), i, np.int32))
    pts = np.concatenate(rows)
    stroke_of_point = np.concatenate(sid)

    feats = np.zeros((len(pts), N_FEATURES), np.float32)
    feats[:, 0] = pts[:, 0]
    feats[:, 1] = pts[:, 1]
    d = np.diff(pts[:, :2], axis=0, prepend=pts[:1, :2])
    feats[:, 2:4] = d
    starts = np.concatenate([[True], stroke_of_point[1:] != stroke_of_point[:-1]])
    ends = np.concatenate([stroke_of_point[1:] != stroke_of_point[:-1], [True]])
    feats[:, 4] = starts
    feats[:, 5] = ends
    dt = np.diff(pts[:, 2], prepend=pts[0, 2])
    feats[:, 6] = np.log1p(np.clip(np.nan_to_num(dt), 0, 60_000)) / 5.0
    return feats, stroke_of_point
