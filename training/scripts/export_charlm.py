"""Build and export a pruned character n-gram LM (asterink_ml/charlm.py) for the browser.

    python training/scripts/export_charlm.py --alphabet RUN/vocab.json --text data/lm/ar.txt \
        [--labels "data/cache/x/*.meta.json"] --order 6 --max-entries 500000 --out RUN/onnx/charlm.json
Format (JSON, gzip it for download): {"order", "alphabet", "tables": [ {context: [total, types,
{char: count}]}, ... ] per context length 0..order-1}. Probability with interpolated Witten-Bell
backoff, exactly as CharNgram.prob; BOS = "\\u0002", EOS = "\\u0003".
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.charlm import CharNgram  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphabet", required=True, help="JSON list (vocab.json / itos.json)")
    ap.add_argument("--text", required=True)
    ap.add_argument("--labels", nargs="*", default=[], help="cache meta files (.json / .meta.jsonl) of training splits")
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--text-chars", type=int, default=0, help="as lm_decode_*.py --text-chars (same LM as tuned)")
    ap.add_argument("--max-entries", type=int, default=500000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    alphabet = {c for c in json.loads(Path(a.alphabet).read_text(encoding="utf-8")) if len(c) == 1}
    lines, n = [], 0
    for t in Path(a.text).read_text(encoding="utf-8").splitlines():
        if a.text_chars and n >= a.text_chars:
            break
        lines.append(t); n += len(t)
    for pat in a.labels:
        for f in glob.glob(pat):
            if f.endswith(".json"):
                lines += [m["text"] for m in json.loads(Path(f).read_text(encoding="utf-8"))]
            else:
                lines += [json.loads(x)["label"] for x in open(f, encoding="utf-8")]
    lm = CharNgram(a.order).train(lines, alphabet).prune(a.max_entries)
    tables = []
    for k in range(a.order):
        tables.append({h: [lm.tot[k][h], lm.types[k][h], d] for h, d in lm.counts[k].items() if h in lm.tot[k]})
    data = json.dumps({"order": a.order, "alphabet": "".join(sorted(alphabet)), "tables": tables},
                      ensure_ascii=False, separators=(",", ":"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(data, encoding="utf-8")
    gz = gzip.compress(data.encode("utf-8"), 9)
    Path(a.out + ".gz").write_bytes(gz)
    print(json.dumps({"lines": len(lines), "entries": lm.size(), "json_mb": round(len(data) / 1e6, 2),
                      "gzip_mb": round(len(gz) / 1e6, 2)}))


if __name__ == "__main__":
    main()
