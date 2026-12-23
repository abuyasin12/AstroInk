"""Readers for CASIA online Chinese handwriting (OLHWDB, NLPR, CASIA; nc track, 2026-11-14).

Formats as documented on https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html:

- POT (isolated characters, OLHWDB1.x): per sample a uint32 sample size, a 4-byte tag whose first
  two bytes are the GB code (stored reversed, so byte order b"\xb0\xa1" reads as tag[1], tag[0]),
  a uint16 stroke count, then int16 (x, y) points; (-1, 0) ends a stroke, (-1, -1) the sample.
- WPTT (text pages, OLHWDB2.x and the ICDAR 2013 competition set): a header (size, "WPTT",
  illustration, code type, code length, data type), then per page the strokes (uint16 points) and
  per line the stroke indices and GB-coded labels (0xffff = unreadable character).

The data has no time channel; callers give it synthetic time, like CROHME. Licence: free for
academic research, commercial use subject to charge; copyright stays with CASIA -> nc track only.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _gb(code: bytes) -> str | None:
    if code == b"\xff\xff":
        return None
    raw = code.rstrip(b"\x00")
    try:
        return raw.decode("gb18030")
    except UnicodeDecodeError:
        return None


def read_pot(path: str | Path | bytes):
    """Yield (char or None, [ (n,2) int arrays ], n_strokes) for every sample in a .pot file."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    pos, n = 0, len(data)
    while pos + 8 <= n:
        # uint16 sample size, 4-byte tag (GB code with the two bytes swapped: "ab c4" = 0xc4ab),
        # uint16 stroke count, then the points (checked on competition_POT: 460-byte samples).
        size = struct.unpack_from("<H", data, pos)[0]
        if size <= 8 or pos + size > n:
            break
        tag = data[pos + 2: pos + 6]
        code = bytes([tag[1], tag[0]]) if tag[1] else bytes([tag[0]])
        n_strokes = struct.unpack_from("<H", data, pos + 6)[0]
        pts = np.frombuffer(data, dtype="<i2", count=(size - 8) // 2, offset=pos + 8).reshape(-1, 2)
        strokes, cur = [], []
        for x, y in pts.tolist():
            if x == -1 and y == 0:
                if cur:
                    strokes.append(np.asarray(cur, np.int32))
                cur = []
            elif x == -1 and y == -1:
                break
            else:
                cur.append((x, y))
        if cur:
            strokes.append(np.asarray(cur, np.int32))
        label = _gb(code) if len(code) == 2 else (code.decode("ascii", "ignore") or None)  # 1 byte: ASCII symbol
        yield label, strokes, n_strokes
        pos += size


def read_wptt(path: str | Path | bytes):
    """Return a list of lines: (chars, None for unreadable ones; [ (n,2) int arrays ])."""
    d = path if isinstance(path, bytes) else Path(path).read_bytes()
    hsize = struct.unpack_from("<i", d, 0)[0]
    assert d[4:8] == b"WPTT", "not a WPTT file"
    code_len = struct.unpack_from("<h", d, hsize - 22)[0]  # header ends: code type (20), code length (2), data type (20)
    pos = hsize
    _sample_len, _page, n_strokes = struct.unpack_from("<iii", d, pos)
    pos += 12
    strokes = []
    for _ in range(n_strokes):
        k = struct.unpack_from("<H", d, pos)[0]
        pos += 2
        strokes.append(np.frombuffer(d, dtype="<u2", count=2 * k, offset=pos).reshape(-1, 2).astype(np.int32))
        pos += 4 * k
    n_lines = struct.unpack_from("<H", d, pos)[0]
    pos += 2
    lines = []
    for _ in range(n_lines):
        ks = struct.unpack_from("<H", d, pos)[0]
        pos += 2
        idx = np.frombuffer(d, dtype="<u2", count=ks, offset=pos).tolist()
        pos += 2 * ks
        kc = struct.unpack_from("<H", d, pos)[0]
        pos += 2
        chars = [_gb(d[pos + i * code_len: pos + (i + 1) * code_len]) for i in range(kc)]
        pos += kc * code_len
        lines.append((chars, [strokes[i] for i in idx if i < len(strokes)]))
    return lines
