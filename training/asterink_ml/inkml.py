"""Minimal InkML reader for online handwriting.

Supports the subset used by MathWriting (and most InkML exports): a flat list of
<trace> elements with "x y [t]" points separated by commas, plus <annotation type=...>
metadata. Written from the W3C InkML specification (https://www.w3.org/TR/InkML/).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

_NS = "{http://www.w3.org/2003/InkML}"


@dataclass(frozen=True)
class Ink:
    """An ink sample.

    strokes: one float64 array per stroke with shape (n_points, 3): x, y, t.
             t is NaN when the source has no time channel.
    annotations: InkML <annotation type="..."> values.
    """

    strokes: tuple[np.ndarray, ...]
    annotations: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str | None:
        """Ground truth: normalizedLabel when present, else label."""
        return self.annotations.get("normalizedLabel") or self.annotations.get("label")

    @property
    def n_points(self) -> int:
        return sum(len(s) for s in self.strokes)


def _parse_trace(text: str) -> np.ndarray:
    rows = []
    for chunk in text.strip().split(","):
        parts = chunk.split()
        if not parts:
            continue
        x, y = float(parts[0]), float(parts[1])
        t = float(parts[2]) if len(parts) > 2 else float("nan")
        rows.append((x, y, t))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 3)


def parse_inkml(xml: str | bytes) -> Ink:
    root = ElementTree.fromstring(xml)
    strokes: list[np.ndarray] = []
    annotations: dict[str, str] = {}
    for el in root.iter():
        tag = el.tag.removeprefix(_NS)
        if tag == "annotation" and el.get("type"):
            annotations[el.get("type")] = el.text or ""
        elif tag == "trace" and el.text and el.text.strip():
            strokes.append(_parse_trace(el.text))
    return Ink(strokes=tuple(strokes), annotations=annotations)


def read_inkml(path: str | Path) -> Ink:
    return parse_inkml(Path(path).read_bytes())
