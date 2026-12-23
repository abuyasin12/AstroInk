"""Character and word error rates of text predictions, split by whether the text was seen in training.

Reads <name>.preds.jsonl files ({"id", "ref", "hyp"}) written by decode_experiments.py and the
cache meta (seen_text, cat) of the split, and prints one JSON line per file. CER counts characters
(Unicode code points, spaces included), WER words; both over the whole set. Line accuracy = exact
match. Text in Chinese has no spaces: WER is then not reported, and CER is 1 - AR (accurate rate)
of the ICDAR Chinese handwriting competitions (substitutions, deletions and insertions).

Usage: python training/scripts/text_report.py --cache data/cache --split unipen/test runs/exp/latin-nc_unipen_test.preds.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def lev(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def rates(pairs) -> dict:
    ce = sum(lev(r, h) for r, h in pairs)
    cn = sum(len(r) for r, _ in pairs)
    we = sum(lev(r.split(), h.split()) for r, h in pairs)
    wn = sum(len(r.split()) for r, _ in pairs)
    return {"n": len(pairs), "cer": round(ce / max(cn, 1), 4), "wer": round(we / max(wn, 1), 4),
            "line_acc": round(sum(r == h for r, h in pairs) / max(len(pairs), 1), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--split", required=True)
    ap.add_argument("preds", nargs="+")
    a = ap.parse_args()
    meta = {}
    for f in sorted((Path(a.cache) / a.split).glob("*.meta.jsonl")):
        for line in open(f, encoding="utf-8"):
            m = json.loads(line)
            meta[m["id"]] = m
    for p in a.preds:
        rows = [json.loads(x) for x in open(p, encoding="utf-8")]
        pairs = [(r["ref"], r["hyp"]) for r in rows]
        out = {"preds": p, "all": rates(pairs)}
        for name, keep in (("seen_text", True), ("unseen_text", False)):
            sub = [(r["ref"], r["hyp"]) for r in rows if meta.get(r["id"], {}).get("seen_text") is keep]
            if sub:
                out[name] = rates(sub)
        cats = sorted({meta.get(r["id"], {}).get("cat") for r in rows} - {None})
        for c in cats:
            out[f"cat_{c}"] = rates([(r["ref"], r["hyp"]) for r in rows if meta.get(r["id"], {}).get("cat") == c])
        print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
