"""Write test/fixtures/features.json: raw strokes and Python features for a few inks, so the
TypeScript port (src/model/features.ts) can be checked for numerical parity.

Only generated strokes are used: the fixture is committed to the public repository, so it must not
contain coordinates from any dataset (MathWriting is CC BY-NC-SA). Usage (from repository root):
    python -I training/scripts/make_feature_fixture.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.preprocess import normalize  # noqa: E402

cases = []
t = np.linspace(0, 1, 30)
cases.append([np.stack([10 * t, 40 * t, 300 * t], 1),            # a slanted stroke
              np.stack([20 + 0 * t, 50 * t, 400 + 300 * t], 1),   # a vertical stroke
              np.array([[5.0, 60.0, 900.0]]),                     # a dot
              np.stack([0 + 30 * t, 70 + 0 * t, 1000 + 200 * t], 1)])  # a bar
cases.append([np.stack([3 * t, 2 * t, np.full(30, np.nan)], 1)])  # no timing
rng = np.random.default_rng(7)
for _ in range(3):  # random smooth multi-stroke "scribbles" with uneven sampling and pauses
    strokes, t0, x0 = [], 0.0, 0.0
    for _ in range(int(rng.integers(3, 9))):
        n = int(rng.integers(1, 60))
        steps = rng.normal(0, 1, (n, 2)).cumsum(0) * rng.uniform(0.5, 4) + [x0, rng.uniform(0, 40)]
        times = t0 + np.cumsum(rng.uniform(4, 20, n))
        strokes.append(np.column_stack([steps, times]))
        t0, x0 = times[-1] + rng.uniform(50, 400), x0 + rng.uniform(10, 40)
    cases.append(strokes)

out = []
for strokes in cases:
    feats, sid = normalize(strokes)
    out.append({
        "strokes": [[[None if np.isnan(v) else float(v) for v in p] for p in s] for s in strokes],
        "features": [[float(v) for v in row] for row in feats],
        "stroke_of_point": [int(v) for v in sid],
    })
dest = ROOT / "test/fixtures/features.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out), encoding="utf-8")
print("written", dest, [len(c["features"]) for c in out])
