"""Which MathWriting / school-math tokens are covered by the open symbol sources?

Prints the raw symbol labels of HWRT, Detexify and UJI v2 that do not map 1:1 onto a
MathWriting token, and the tokens without any open sample. Used to write symbolmap.py.
Usage (from repository root): python -I training/scripts/symbol_coverage.py
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

RAW = ROOT / "data" / "raw"
mw = Counter(t for m in CachedSplit(ROOT / "data/cache/mathwriting/train").meta for t in tokenize(m["label"]))
sm = Counter(t for l in open(ROOT / "analysis/schoolmath/prompts_v1.jsonl", encoding="utf-8")
             for t in tokenize(json.loads(l)["latex"]))

hwrt = {}
with open(RAW / "hwrt/symbols.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter=";", quotechar="'"):
        hwrt[r["latex"]] = int(r["training_samples"]) + int(r["test_samples"])
dx = {s["command"]: s for s in json.load(open(RAW / "detexify/symbols.json", encoding="utf-8"))}
uji = Counter(re.findall(r"^WORD (\S+) ", (RAW / "uji-pen-v2/ujipenchars2.txt").read_text(encoding="latin-1"), re.M))

print("HWRT labels not a MathWriting token:", sorted(k for k in hwrt if k not in mw))
print()
print("Detexify math-mode commands not a MathWriting token (first 120):",
      sorted(k for k, s in dx.items() if s.get("mathmode") and k not in mw)[:120])
print()
print("UJI labels:", sorted(uji))
print()
covered = set(hwrt) | {k for k in dx} | set(uji)
syntactic = {"{", "}", "^", "_", " ", "&", "\\\\", "\\begin{matrix}", "\\end{matrix}"}
print("school-math tokens without open sample:", sorted(t for t in sm if t not in covered and t not in syntactic))
print("MathWriting tokens without open sample:", sorted(t for t in mw if t not in covered and t not in syntactic))
