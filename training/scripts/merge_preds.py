"""Score sharded prediction files of decode_experiments.py together.

Usage:
    python training/scripts/merge_preds.py OUT.json PREFIX [--total N]
Reads runs/exp/PREFIX_s*.preds.jsonl (or PREFIX.preds.jsonl), scores all pairs with the
MathWriting metric and writes OUT.json. --total counts formulas that could not be scored
(e.g. CROHME labels that could not be normalised) as errors in the expression rate. --equiv adds
the score under notation equivalence (metrics.braces_equivalent), reported next to the strict one.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.metrics import braces_equivalent, score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("prefix")
ap.add_argument("--total", type=int, default=0)
ap.add_argument("--equiv", action="store_true", help="also score with braces_equivalent (CROHME comparison)")
a = ap.parse_args()
files = sorted(glob.glob(str(ROOT / "runs" / "exp" / f"{a.prefix}_s*.preds.jsonl"))) or \
    [str(ROOT / "runs" / "exp" / f"{a.prefix}.preds.jsonl")]
pairs, seen = [], set()
for f in files:
    for line in open(f, encoding="utf-8"):
        p = json.loads(line)
        if p["id"] in seen:
            continue
        seen.add(p["id"])
        pairs.append((p["ref"], p["hyp"]))
sc = score(pairs).as_dict(20)
res = {"prefix": a.prefix, "files": len(files), "n": sc["n"], "cer": sc["cer"], "exprate": sc["exprate"],
       "exprate_le1": sc["exprate_le1"], "exprate_le2": sc["exprate_le2"]}
if a.equiv:
    eq = score(pairs, canon=braces_equivalent).as_dict(0)
    res.update(equiv_exprate=eq["exprate"], equiv_cer=eq["cer"])
if a.total:
    k = a.total / sc["n"]
    res.update(total=a.total, exprate_all=round(sc["exprate"] / k, 5), exprate_le1_all=round(sc["exprate_le1"] / k, 5),
               exprate_le2_all=round(sc["exprate_le2"] / k, 5))
    if a.equiv:
        res.update(equiv_exprate_all=round(res["equiv_exprate"] / k, 5))
Path(a.out).write_text(json.dumps({**res, "score": sc}, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res))
