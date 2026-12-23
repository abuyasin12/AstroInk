"""Extract LaTeX formulas from web text (OpenWebMath parquet files) for the language model.

Usage:
    python training/scripts/build_lm_corpus.py OUT.txt FILE.parquet [FILE.parquet ...]
Formulas between $..$, $$..$$, \\(..\\) and \\[..\\] are normalised to MathWriting conventions
(asterink_ml/latexnorm.py), must use only recognizer tokens, pass the structural grammar and
have 3-150 tokens. Exact MathWriting valid/test labels are removed (no test text in the LM).
OpenWebMath: ODC-By 1.0 (plus Common Crawl terms); keep the source list next to the output.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.grammar import load_grammar  # noqa: E402
from asterink_ml.latexnorm import Unsupported, normalize_latex  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402

MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)

out_path, files = Path(sys.argv[1]), sys.argv[2:]
cache = ROOT / "data" / "cache"
vocab_list = json.loads((ROOT / "runs" / "pod" / "nc-v1" / "vocab.json").read_text(encoding="utf-8"))
vocab = set(vocab_list)
grammar = load_grammar(ROOT / "analysis" / "grammar" / "rules.json", vocab_list)
held_out = set()
for sp in ("mathwriting/valid", "mathwriting/test"):
    if (cache / sp).exists():
        held_out |= {m["label"] for m in CachedSplit(cache / sp).meta}
seen: set[str] = set()
stats = {"docs": 0, "found": 0, "kept": 0, "unsupported": 0, "grammar": 0, "length": 0, "held_out": 0}
with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
    for f in files:
        table = pq.ParquetFile(f)
        for batch in table.iter_batches(columns=["text"], batch_size=2000):
            for text in batch.column(0).to_pylist():
                stats["docs"] += 1
                for m in MATH.finditer(text or ""):
                    raw = next(g for g in m.groups() if g is not None)
                    stats["found"] += 1
                    if len(raw) > 400:
                        stats["length"] += 1
                        continue
                    try:
                        s = normalize_latex(raw, vocab)
                    except (Unsupported, RecursionError):
                        stats["unsupported"] += 1
                        continue
                    toks = tokenize(s)
                    if not 3 <= len(toks) <= 150:
                        stats["length"] += 1
                        continue
                    if not grammar.check(toks):
                        stats["grammar"] += 1
                        continue
                    if s in held_out:
                        stats["held_out"] += 1
                        continue
                    if s in seen:
                        continue
                    seen.add(s)
                    fh.write(s + "\n")
                    stats["kept"] += 1
        print({"file": f, **stats}, flush=True)
(out_path.with_suffix(".json")).write_text(json.dumps({"sources": files, **stats}, indent=1), encoding="utf-8")
