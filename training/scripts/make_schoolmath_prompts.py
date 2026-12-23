"""Generate the prompt list for the hand-written school-math test set (design decision B2)
and check every token against the MathWriting vocabulary.

Usage (from repository root):
    python -I training/scripts/make_schoolmath_prompts.py [N] [SEED]
Writes analysis/schoolmath/prompts_v1.jsonl and prints a coverage report.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.schoolmath import generate  # noqa: E402
from asterink_ml.tokens import normalize_spaces, tokenize  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
exprs = generate(n, seed)

mw_vocab = set()
for m in CachedSplit(ROOT / "data" / "cache" / "mathwriting" / "train").meta:
    mw_vocab.update(tokenize(m["label"]))

unknown = Counter(t for e in exprs for t in tokenize(e.latex) if t not in mw_vocab)
bad_spacing = [e.latex for e in exprs if normalize_spaces(e.latex) != e.latex]
print(f"{len(exprs)} expressions; categories {Counter(e.category for e in exprs)}; "
      f"profiles {Counter(e.profile for e in exprs)}")
print("tokens not in MathWriting vocab:", dict(unknown) or "none")
print("labels violating the space rule:", len(bad_spacing))
for e in exprs[:20]:
    print(f"  [{e.profile:8}] {e.category:22} {e.latex}")

out = ROOT / "analysis" / "schoolmath" / "prompts_v1.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8", newline="\n") as fh:
    for i, e in enumerate(exprs):
        fh.write(json.dumps({"id": f"sm1-{i:04d}", "latex": e.latex, "category": e.category,
                             "profile": e.profile}, ensure_ascii=False) + "\n")
print("written", out)
