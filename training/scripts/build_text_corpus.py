"""Plain-text corpus for a character language model, from a Wikipedia parquet shard (2026-11-14).

Wikipedia text is CC BY-SA 4.0; a language model trained on it is used for the nc reference
models only, until the share-alike question for model weights is settled (plan-text-recognition).

Articles are split into sentences; sentences are cut into segments whose length matches the task
(--min-len/--max-len characters, e.g. a handwritten line), cleaned the way the labels are
(--script arabic: no tashkeel/tatweel, as asterink_ml.arabic.clean_text), and kept only when at
least 98% of their characters are in the model alphabet (--vocab: a JSON list of characters).
Lines whose text equals a test label (--exclude: files with one label per line, or .meta.json /
.meta.jsonl caches) are dropped, so the LM cannot have seen a test line.

    python training/scripts/build_text_corpus.py --parquet wiki-ar.parquet --vocab runs/opt/arabic-mu/vocab.json \
        --script arabic --min-len 20 --max-len 90 --chars 30000000 --out data/lm/ar.txt
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))

SENT = re.compile(r"(?<=[.!?。！？؟])\s*")


def labels_of(path: Path) -> list[str]:
    if path.suffix == ".json":
        return [m.get("text") or m.get("label") or "" for m in json.loads(path.read_text(encoding="utf-8"))]
    if path.suffix == ".jsonl":
        return [json.loads(x).get("label", "") for x in open(path, encoding="utf-8")]
    return path.read_text(encoding="utf-8").splitlines()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True, help="Wikipedia parquet shards or .txt files")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--script", choices=("arabic", "latin", "han"), default="latin")
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=80)
    ap.add_argument("--chars", type=int, default=30_000_000)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    vocab = json.loads(Path(a.vocab).read_text(encoding="utf-8"))
    alphabet = {c for c in vocab if len(c) == 1}
    clean = None
    if a.script == "arabic":
        from asterink_ml.arabic import clean_text
        clean = clean_text
    excl = set()
    for e in a.exclude:
        for p in Path().glob(e) if any(ch in e for ch in "*?[") else [Path(e)]:
            excl |= {" ".join(t.split()) for t in labels_of(p)}
    rng = random.Random(0)
    out, total, seen = [], 0, 0
    for pf in a.parquet:
        if pf.endswith(".txt"):  # plain text (e.g. public-domain books): paragraphs as "articles"
            texts = Path(pf).read_text(encoding="utf-8", errors="ignore").split("\n\n")
        else:
            texts = pq.read_table(pf, columns=["text"]).column("text").to_pylist()
        rng.shuffle(texts)
        for art in texts:
            art = unicodedata.normalize("NFC", art)
            for para in art.split("\n"):
                para = para.strip()
                if len(para) < a.min_len or para.startswith(("|", "{", "=", "*", "#")):
                    continue
                for sent in SENT.split(para):
                    sent = clean(sent) if clean else " ".join(sent.split())
                    while len(sent) >= a.min_len:
                        n = rng.randint(a.min_len, a.max_len)
                        seg = sent[:n]
                        if n < len(sent) and a.script != "han":  # cut at a word boundary
                            cut = seg.rfind(" ")
                            seg = seg[:cut] if cut >= a.min_len else seg
                        sent = sent[len(seg):].strip()
                        seen += 1
                        if not seg or seg in excl:
                            continue
                        if sum(c in alphabet for c in seg) < 0.98 * len(seg):
                            continue
                        out.append("".join(c for c in seg if c in alphabet))
                        total += len(out[-1])
                if total >= a.chars:
                    break
            if total >= a.chars:
                break
        if total >= a.chars:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(json.dumps({"lines": len(out), "chars": total, "segments_seen": seen, "excluded_labels": len(excl),
                      "sources": a.parquet}, ensure_ascii=False))


if __name__ == "__main__":
    main()
