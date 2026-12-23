"""Overschrijf-tool: turn an image of handwriting into pen strokes by tracing its lines (2026-11-14).

Idea (the user's): follow the written lines in reading order -- left to right, or right to left
for Arabic script -- and from the top line to the bottom line, at a constant pen speed. That
gives ink for the many datasets that only have scans (KHATT, Muharaf, RIMES, ...).

Steps:
1. binarise (Otsu) and thin the ink to a one-pixel skeleton (Zhang-Suen);
2. cut the skeleton into edges between end points and junctions (plus closed loops);
3. split the image into text lines (gaps in the horizontal ink profile), top to bottom;
4. per line, walk the edges as a pen would: start at the first free end point in reading order,
   at a junction continue along the straightest unvisited edge, lift the pen when stuck, and
   start again at the next free edge in reading order. Closed loops (o, 0) are drawn
   counter-clockwise from their leftmost point, the usual direction in Latin script;
5. give the strokes time at a constant speed, with a pause per pen lift.

What it cannot know: the real stroke order at crossings, where the writer lifted the pen inside
a connected shape, and the speed.
Licence note: ink traced from a dataset image is derived from that dataset and keeps its licence.
"""
from __future__ import annotations

import numpy as np

SPEED = 0.15      # px per ms: about 5 letter heights per second at 32 px per letter height
LIFT_MS = 120.0   # pause per pen lift
NB = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]  # clockwise from NW


def otsu(gray: np.ndarray) -> np.ndarray:
    """uint8 grayscale, ink dark -> bool ink mask."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    sigma = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return gray < np.argmax(sigma)


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a bool mask (vectorised)."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = [img[1 + dy: img.shape[0] - 1 + dy, 1 + dx: img.shape[1] - 1 + dx] for dy, dx in
                 [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]]  # P2..P9
            c = img[1:-1, 1:-1]
            B = sum(P)
            seq = P + [P[0]]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                cond = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                cond = (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            rm = (c == 1) & (B >= 2) & (B <= 6) & (A == 1) & cond
            if rm.any():
                img[1:-1, 1:-1][rm] = 0
                changed = True
        if not changed:
            return destair(img[1:-1, 1:-1].astype(bool))


def destair(sk: np.ndarray) -> np.ndarray:
    """Remove the corner pixel of 2x2 'staircase' steps that Zhang-Suen leaves on diagonals
    (Holt et al. 1987), so a diagonal line has two neighbours per pixel instead of three."""
    img = np.pad(sk.astype(np.uint8), 1)
    for a, b, c in [((-1, 0), (0, 1), (1, -1)), ((0, 1), (1, 0), (-1, -1)),
                    ((1, 0), (0, -1), (-1, 1)), ((0, -1), (-1, 0), (1, 1))]:
        H, W = img.shape
        sh = lambda d: img[1 + d[0]: H - 1 + d[0], 1 + d[1]: W - 1 + d[1]]
        rm = (img[1:-1, 1:-1] == 1) & (sh(a) == 1) & (sh(b) == 1) & (sh(c) == 0)
        img[1:-1, 1:-1][rm] = 0
    return img[1:-1, 1:-1].astype(bool)


def _neighbours(sk: np.ndarray, y: int, x: int):
    h, w = sk.shape
    for dy, dx in NB:
        yy, xx = y + dy, x + dx
        if 0 <= yy < h and 0 <= xx < w and sk[yy, xx]:
            yield yy, xx


def edges_of(sk: np.ndarray):
    """Skeleton -> list of pixel paths [(y, x), ...] between nodes (degree != 2), plus loops."""
    ys, xs = np.nonzero(sk)
    deg = {}
    h, w = sk.shape
    for y, x in zip(ys.tolist(), xs.tolist()):
        ring = [bool(sk[y + dy, x + dx]) if 0 <= y + dy < h and 0 <= x + dx < w else False for dy, dx in NB]
        cn = sum(ring[i] and not ring[i - 1] for i in range(8))  # runs of ink around the pixel
        deg[(y, x)] = cn if cn != 1 or sum(ring) <= 2 else 1  # crossing number: 1 end, 2 line, 3+ junction
    nodes = {p for p, d in deg.items() if d != 2}
    used: set = set()  # visited (pixel, pixel) steps
    paths = []
    for n in sorted(nodes):
        for nb in _neighbours(sk, *n):
            if (n, nb) in used:
                continue
            path, prev, cur = [n], n, nb
            used.add((n, nb)); used.add((nb, n))
            while cur not in nodes:
                path.append(cur)
                nxt = [q for q in _neighbours(sk, *cur) if q != prev and (cur, q) not in used]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                used.add((prev, cur)); used.add((cur, prev))
            path.append(cur)
            paths.append(path)
    on_path = {p for path in paths for p in path}
    rest = {p for p in deg if p not in on_path and p not in nodes}
    while rest:  # closed loops without nodes
        start = min(rest, key=lambda p: (p[1], p[0]))
        path, prev, cur = [start], None, start
        rest.discard(start)
        while True:
            nxt = [q for q in _neighbours(sk, *cur) if q in rest and q != prev]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
            rest.discard(cur)
        path.append(start)
        if len(path) > 3:
            area = sum(path[i][1] * path[i + 1][0] - path[i + 1][1] * path[i][0] for i in range(len(path) - 1))
            if area > 0:  # make it counter-clockwise on screen (y down): signed area < 0
                path = path[::-1]
            paths.append(path)
    return paths


def text_lines(mask: np.ndarray, min_gap: int = 3):
    """Row ranges of text lines: runs of rows with ink, separated by >= min_gap empty rows."""
    rows = mask.any(axis=1)
    out, start, empty = [], None, 0
    for y, r in enumerate(rows.tolist() + [False] * min_gap):
        if r:
            if start is None:
                start = y
            empty = 0
        elif start is not None:
            empty += 1
            if empty >= min_gap:
                out.append((start, y - empty + 1))
                start, empty = None, 0
    return out or [(0, mask.shape[0])]


def _dir(path, at_start: bool, k: int = 5):
    a, b = (path[0], path[min(k, len(path) - 1)]) if at_start else (path[-1], path[max(len(path) - 1 - k, 0)])
    v = np.array([b[1] - a[1], b[0] - a[0]], np.float64)  # direction leaving the node (x, y)
    n = np.linalg.norm(v)
    return v / n if n else v


def prune(paths, spur: int = 6):
    """Drop spurs: short edges from a junction to a free end, left by thinning at thick corners and
    stroke ends. An isolated short edge (a dot) stays."""
    for _ in range(2):
        count = {}
        for p in paths:
            for e in (p[0], p[-1]):
                count[e] = count.get(e, 0) + 1
        keep = []
        for p in paths:
            a, b = count[p[0]], count[p[-1]]
            if len(p) < spur and ((a == 1) != (b == 1)):
                continue
            keep.append(p)
        if len(keep) == len(paths):
            break
        paths = keep
    return paths


def walk(paths, rtl: bool = False, min_len: int = 2, spur: int = 6):
    """Order and orient edge paths into pen strokes. Returns a list of [(x, y), ...] polylines."""
    paths = prune([p for p in paths if len(p) >= min_len], spur)
    if not paths:
        return []
    ends = {}
    for i, p in enumerate(paths):
        ends.setdefault(p[0], []).append((i, True))
        ends.setdefault(p[-1], []).append((i, False))
    free = set(range(len(paths)))
    sign = -1 if rtl else 1

    def reading_key(i):
        p = paths[i]
        x = min(q[1] for q in (p[0], p[-1])) if not rtl else max(q[1] for q in (p[0], p[-1]))
        return sign * x

    strokes = []
    while free:
        i = min(free, key=reading_key)
        p = paths[i]
        # start from the end that comes first in reading order (end points before junctions)
        start_first = (sign * p[0][1], len(ends.get(p[0], [])) > 1) <= (sign * p[-1][1], len(ends.get(p[-1], [])) > 1)
        seq = list(p) if start_first else list(p[::-1])
        free.discard(i)
        while True:
            node = seq[-1]
            incoming = -_dir(seq[-6:] if len(seq) >= 6 else seq, at_start=False)
            best, best_cos = None, -2.0
            for j, at_start in ends.get(node, []):
                if j not in free:
                    continue
                c = float(np.dot(incoming, _dir(paths[j], at_start)))
                if c > best_cos:
                    best, best_cos = (j, at_start), c
            if best is None:
                break
            j, at_start = best
            free.discard(j)
            seq += list(paths[j][1:]) if at_start else list(paths[j][::-1][1:])
        strokes.append([(x, y) for y, x in seq])
    return strokes


def smooth(s: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along a pixel path (removes the staircase of the skeleton); ends kept."""
    if sigma <= 0 or len(s) < 3:
        return s
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(s, ((r, r), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(padded[:, j], k, mode="valid") for j in range(s.shape[1])])


def retrace(gray: np.ndarray, rtl: bool = False, speed: float = SPEED, lift_ms: float = LIFT_MS,
            mask: np.ndarray | None = None, smooth_px: float = 1.5):
    """Image of handwriting -> strokes [(n, 3) x, y, t (ms)], lines top to bottom, reading order."""
    mask = otsu(gray) if mask is None else mask
    sk = thin(mask)
    strokes = []
    for y0, y1 in text_lines(mask):
        band = np.zeros_like(sk)
        band[y0:y1] = sk[y0:y1]
        for s in walk(edges_of(band), rtl):
            strokes.append(np.array(s, np.float64))
    out, t0 = [], 0.0
    for s in strokes:
        s = smooth(s, smooth_px)
        d = np.concatenate([[0.0], np.linalg.norm(np.diff(s, axis=0), axis=1)])
        t = t0 + np.cumsum(d) / speed
        out.append(np.column_stack([s, t]))
        t0 = t[-1] + lift_ms
    return out


def render(strokes, px_per_unit: float = 32.0, width: float = 3.0, pad: int = 8) -> np.ndarray:
    """Polylines in letter-height units [(n, >=2) x, y] -> uint8 image, ink dark on white."""
    import cv2
    pts = np.concatenate([s[:, :2] for s in strokes])
    x0, y0 = pts.min(0)
    W = int((pts[:, 0].max() - x0) * px_per_unit) + 2 * pad + 1
    H = int((pts[:, 1].max() - y0) * px_per_unit) + 2 * pad + 1
    img = np.full((H, W), 255, np.uint8)
    shift = 4  # sub-pixel precision
    for s in strokes:
        q = ((s[:, :2] - [x0, y0]) * px_per_unit + pad) * (1 << shift)
        q = q.round().astype(np.int32).reshape(-1, 1, 2)
        if len(q) == 1:
            q = np.concatenate([q, q])
        cv2.polylines(img, [q], False, 0, max(int(round(width)), 1), cv2.LINE_AA, shift)
    return img
