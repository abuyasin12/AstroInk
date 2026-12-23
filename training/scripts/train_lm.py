"""Train the token LaTeX language model (asterink_ml/lm.py).

Usage (from repository root):
    python training/scripts/train_lm.py --out runs/lm-nc --splits mathwriting/train,mathwriting/synthetic
    python training/scripts/train_lm.py --out runs/lm-web --text data/lm/owm.txt [--splits ...]
Validation: perplexity on MathWriting valid labels. Saves OUT/best.pt and OUT/log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.lm import LMConfig, TokenLM  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402


def batches(seqs, size, rng, shuffle=True):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    return chunks


def tensors(seqs, idx, c: LMConfig):
    L = max(len(seqs[i]) for i in idx) + 1
    inp = torch.full((len(idx), L), c.pad_id, dtype=torch.long)
    tgt = torch.full((len(idx), L), c.pad_id, dtype=torch.long)
    for b, i in enumerate(idx):
        s = seqs[i]
        inp[b, : len(s) + 1] = torch.tensor([c.bos_id] + s)
        tgt[b, : len(s) + 1] = torch.tensor(s + [c.eos_id])
    return inp, tgt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default=str(ROOT / "runs" / "pod" / "nc-v1" / "vocab.json"))
    ap.add_argument("--splits", default="", help="cache splits whose labels are training text")
    ap.add_argument("--text", default="", help="text file, one normalised formula per line")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--valid", default="mathwriting/valid", help="cache split whose labels measure perplexity")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.load(a.vocab)
    texts = []
    for sp in filter(None, a.splits.split(",")):
        texts += [m["label"] for m in CachedSplit(Path(a.cache) / sp).meta]
    if a.text:
        texts += Path(a.text).read_text(encoding="utf-8").split("\n")
    seqs = [vocab.encode(t) for t in texts if t]
    seqs = [s for s in seqs if 0 < len(s) <= 150 and vocab.unk not in s]
    valid = [vocab.encode(m["label"]) for m in CachedSplit(Path(a.cache) / a.valid).meta]
    c = LMConfig(vocab_size=len(vocab), hidden=a.hidden, layers=a.layers, pad_id=vocab.pad, bos_id=vocab.bos,
                 eos_id=vocab.eos)
    dev = torch.device(a.device)
    model = TokenLM(c).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(0)
    total = a.epochs * math.ceil(len(seqs) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    print({"train_seqs": len(seqs), "valid": len(valid)}, flush=True)
    best, step, t0 = float("inf"), 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for idx in batches(seqs, a.batch, rng):
            inp, tgt = tensors(seqs, idx, c)
            lp, _ = model(inp.to(dev))
            loss = F.nll_loss(lp.reshape(-1, c.vocab_size), tgt.to(dev).reshape(-1), ignore_index=c.pad_id)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 500 == 0:
                print({"step": step, "of": total, "loss": round(loss.item(), 4), "sec": round(time.time() - t0)},
                      flush=True)
        model.eval()
        nll, n = 0.0, 0
        with torch.no_grad():
            for idx in batches(valid, 512, rng, shuffle=False):
                inp, tgt = tensors(valid, idx, c)
                lp, _ = model(inp.to(dev))
                nll += F.nll_loss(lp.reshape(-1, c.vocab_size), tgt.to(dev).reshape(-1), ignore_index=c.pad_id,
                                  reduction="sum").item()
                n += int((tgt != c.pad_id).sum())
        ppl = math.exp(nll / n)
        rec = {"epoch": ep + 1, "valid_ppl": round(ppl, 4), "step": step}
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if ppl < best:
            best = ppl
            torch.save({"model": model.state_dict(), "config": c.to_dict(), "valid_ppl": ppl,
                        "sources": {"splits": a.splits, "text": a.text}}, out / "best.pt")


if __name__ == "__main__":
    main()
