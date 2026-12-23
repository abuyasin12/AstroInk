"""Reader for UNIPEN-format online handwriting (UNIPEN train_r01_v07, PluColl; 2026-11-14).

A UNIPEN file is a list of keywords (lines starting with "."); ink comes as components, each a
.PEN_DOWN or .PEN_UP keyword followed by point lines ("x y [p ...]"). .SEGMENT <level> <range>
<quality> "<label>" names a span of components; component numbers count PEN_DOWN and PEN_UP
components alike (checked on UNIPEN abm/ca0: segment indices run past the number of pen-down
components). An empty .PEN_UP is no component. The y axis points up (UNIPEN convention; seen
in every source we plotted), so strokes_of() flips it to screen coordinates. A range is "a-b", "a", "a,b,c" or point-precise "a:i-b:j"; point offsets are
ignored here (whole components). Only PEN_DOWN components are ink; PEN_UP ones are hover traces.

In the UNIPEN CD-ROM layout, data/<category>/<source>/<file>.dat holds the segments and
.INCLUDEs the ink file include/<source>/data/<file>.dat (plus a .doc with the setup, e.g.
.POINTS_PER_SECOND).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

SEG = re.compile(r'^\.SEGMENT\s+(\S+)\s+(\S+)(?:\s+(\S+))?(?:\s+"(.*)")?\s*$')


def _parse_range(r: str) -> list[int]:
    out: list[int] = []
    for part in r.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a.split(":")[0]), int(b.split(":")[0])
            out.extend(range(a, b + 1))
        else:
            out.append(int(part.split(":")[0]))
    return out


class InkFile:
    """Components and settings of one UNIPEN ink file (and the files it includes)."""

    def __init__(self, path: Path, root: Path | None = None):
        self.components: list[tuple[bool, np.ndarray]] = []
        self.keywords: dict[str, str] = {}
        self.segments: list[tuple[str, list[int], str, str]] = []
        self._read(Path(path), root or Path(path).parent)

    def _read(self, path: Path, root: Path) -> None:
        down, pts = None, []

        def flush():
            # A .PEN_UP without points only ends the previous stroke; it is not a component
            # (apd: 19 PEN_DOWN + 19 empty PEN_UP, segments run 0-18). PEN_UP with hover points is.
            if down is not None and pts:
                self.components.append((down, np.array([q[:2] for q in pts], dtype=np.float64)))

        for raw in path.read_text(encoding="latin-1", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("."):
                key = line.split(None, 1)[0]
                if key in (".PEN_DOWN", ".PEN_UP"):
                    flush()
                    down, pts = key == ".PEN_DOWN", []
                    continue
                if key == ".DT":
                    continue
                flush()
                down, pts = None, []
                if key == ".INCLUDE":
                    inc = line.split(None, 1)[1].strip()
                    for cand in (root / inc, path.parent / inc):
                        if cand.exists():
                            self._read(cand, root)
                            break
                elif key == ".SEGMENT":
                    m = SEG.match(line)
                    if m:
                        level, rng, quality, label = m.groups()
                        try:
                            label = re.sub(r'\\(["\\])', r"\1", label or "")  # UNIPEN escapes \" and \\
                            self.segments.append((level, _parse_range(rng), quality or "", label))
                        except ValueError:
                            pass
                else:
                    parts = line.split(None, 1)
                    self.keywords.setdefault(parts[0], parts[1].strip() if len(parts) > 1 else "")
            elif down is not None:
                vals = line.split()
                try:
                    pts.append([float(v) for v in vals[:3]] if len(vals) >= 2 else None)
                except ValueError:
                    continue
                if pts[-1] is None:
                    pts.pop()
        flush()

    def rate(self) -> float:
        try:
            return float(self.keywords.get(".POINTS_PER_SECOND", "100").split()[0])
        except ValueError:
            return 100.0

    def strokes_of(self, comps: list[int]) -> list[np.ndarray]:
        """Pen-down strokes of the given components as (n, 3) arrays x, y, t (ms; synthetic grid)."""
        dt = 1000.0 / self.rate()
        out, t0 = [], 0.0
        for c in comps:
            if 0 <= c < len(self.components):
                down, a = self.components[c]
                if down and len(a):
                    t = t0 + np.arange(len(a)) * dt
                    out.append(np.stack([a[:, 0], -a[:, 1], t], axis=1))  # UNIPEN y points up
                    t0 = t[-1] + dt
            else:
                return []
        return out


def read_hwr(path: Path, rate: float = 100.0) -> list[np.ndarray]:
    """PluColl .hwr file: lines "x y p" at `rate` Hz, p > 0 = pen down (p = 0: hover)."""
    a = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if a.size == 0:
        return []
    t = np.arange(len(a)) * 1000.0 / rate
    down = a[:, 2] > 0
    out, start = [], None
    for i, d in enumerate(down.tolist() + [False]):
        if d and start is None:
            start = i
        elif not d and start is not None:
            out.append(np.stack([a[start:i, 0], a[start:i, 1], t[start:i]], axis=1))
            start = None
    return out
