"""Check how well tokens.normalize_spaces reproduces the spacing of MathWriting labels.

Usage (from repository root): python -I training/scripts/check_space_rule.py [split]
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.tokens import normalize_spaces, tokenize  # noqa: E402

split = sys.argv[1] if len(sys.argv) > 1 else "train"
labels = [m["label"] for m in CachedSplit(ROOT / "data" / "cache" / "mathwriting" / split).meta]
changed = [lab for lab in labels if normalize_spaces(lab) != lab]
ctx = Counter()
for lab in changed:
    toks = tokenize(lab)
    for k, t in enumerate(toks):
        if t == " ":
            ctx[(toks[k - 1] if k else "^", toks[k + 1] if k + 1 < len(toks) else "$")] += 1
print(f"{split}: {len(changed)} of {len(labels)} labels differ ({len(changed) / len(labels):.2%})")
print("most common contexts of spaces the rule removes:", ctx.most_common(15))
print("examples:", changed[:5])
