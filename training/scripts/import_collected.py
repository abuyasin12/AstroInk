"""Import ink exported by tools/collect (JSONL) into the cache as an evaluation split.

Usage (from repository root):
    python -I training/scripts/import_collected.py OUT_SPLIT FILE.jsonl [FILE.jsonl ...]
    e.g. python -I training/scripts/import_collected.py schoolmath/test-v1 ~/Downloads/asterink-ink-*.jsonl
Writes data/cache/<OUT_SPLIT>/ (same format as the MathWriting cache) and prints counts.
Raw exports should also be kept, unchanged, under data/raw/schoolmath/.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402


def main() -> None:
    out_split, files = sys.argv[1], sys.argv[2:]
    items, writers, profiles, kinds = [], Counter(), Counter(), Counter()
    for f in files:
        for k, line in enumerate(Path(f).read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            s = json.loads(line)
            kinds[s.get("kind", "math")] += 1  # exports before text support carry no kind: math
            strokes = [np.asarray([[p[0], p[1], p[2]] for p in st], dtype=np.float64) for st in s["strokes"] if st]
            feats, stroke = normalize(strokes)
            sid = f"{s['writer']}-{s['prompt_id']}-{k}"
            items.append(({"id": sid, "label": s["label"], "kind": s.get("kind", "math"), "lang": s.get("lang"),
                           "profile": s.get("profile"),
                           "category": s.get("category"), "writer": s["writer"],
                           "pointer_types": s.get("pointer_types"), "n_strokes": len(strokes)}, feats, stroke))
            writers[s["writer"]] += 1
            profiles[s.get("profile")] += 1
    if len(kinds) > 1:  # math labels are LaTeX tokens, text labels are plain Unicode: never one split
        sys.exit(f"mixed kinds {dict(kinds)}: import math and text exports into separate splits")
    write_shard(ROOT / "data" / "cache" / out_split, 0, items)
    print(f"{len(items)} samples from {len(writers)} writers -> data/cache/{out_split}; profiles {dict(profiles)}")


if __name__ == "__main__":
    main()
