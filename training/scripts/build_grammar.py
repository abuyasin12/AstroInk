"""Learn the structural LaTeX rules (asterink_ml/grammar.py) and check them on all labels.

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/build_grammar.py [SPLIT ...]
Default splits: mathwriting/train mathwriting/synthetic. Writes analysis/grammar/rules.json.
The rules are facts about LaTeX syntax (e.g. \\frac takes two groups), not data.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.grammar import Grammar, learn_rules  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

splits = sys.argv[1:] or ["mathwriting/train", "mathwriting/synthetic"]
labels = [m["label"] for sp in splits for m in CachedSplit(ROOT / "data" / "cache" / sp).meta]
rules = learn_rules(labels)
out = ROOT / "analysis" / "grammar"
out.mkdir(parents=True, exist_ok=True)
(out / "rules.json").write_text(rules.to_json(), encoding="utf-8")
vocab = json.loads((ROOT / "runs" / "pod" / "nc-v1" / "vocab.json").read_text(encoding="utf-8"))
g = Grammar(rules, vocab)
report = {}
for sp in splits + ["mathwriting/valid", "mathwriting/test"]:
    labs = [m["label"] for m in CachedSplit(ROOT / "data" / "cache" / sp).meta]
    bad = [lab for lab in labs if not g.check(tokenize(lab))]
    report[sp] = {"n": len(labs), "rejected": len(bad), "examples": bad[:5]}
print(json.dumps({"args": rules.args, "optional": sorted(rules.optional)}, ensure_ascii=False))
print(json.dumps(report, indent=1, ensure_ascii=False))
