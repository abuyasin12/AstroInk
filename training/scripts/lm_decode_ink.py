"""CTC decoding of the ink recognizers with a character n-gram LM (2026-11-14).

For text in scripts whose training texts repeat across writers (CASIA): the attention decoder
learns those texts by heart and writes them where they do not occur (ICDAR 2013: 67% CER against
11.6% for the CTC head of the same model). The CTC head reads per frame; an LM trained on other
text (Wikipedia) adds the language knowledge. Ensembles average the CTC probabilities of models
with the same vocabulary. alpha/beta are tuned on --tune-split (e.g. validation lines with text
not in training, --tune-ids), then the --tests are decoded.

    python training/scripts/lm_decode_ink.py --runs runs/opt/zh3 --tune-split casia/valid \
        --tune-ids runs/opt/casia_valid_unseen.txt --tests casia/test13,casia/test2x \
        --text data/lm/zh.txt --order 5 --out runs/opt/zh3-lm
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.charlm import CharNgram, ctc_beam_lm  # noqa: E402
from asterink_ml.data import InkDataset  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402
from text_report import rates  # noqa: E402

LM = None
ITOS: list = []


@torch.no_grad()
def ctc_logprobs(runs, split, ids, device):
    vocab = Vocab.load(Path(runs[0]) / "vocab.json")
    models = []
    for r in runs:
        st = torch.load(Path(r) / "best.pt", map_location=device)
        m = InkRecognizer(ModelConfig(**st["config"])).to(device).eval()
        m.load_state_dict(st["model"])
        models.append(m)
    keep = set(ids) if ids else None
    idx = [i for i, m in enumerate(split.meta) if keep is None or m["id"] in keep]
    ds = InkDataset(split, vocab, idx, max_points=100000, max_tokens=10000)
    out = []
    for k in range(len(ds)):
        feats, stroke, _, label, sid = ds.get(k)
        x = torch.from_numpy(feats).unsqueeze(0).to(device)
        n = torch.tensor([len(feats)], device=device)
        s = torch.from_numpy(stroke).unsqueeze(0).to(device)
        p = 0
        for m in models:
            mem, _, enc_len, _ = m.encoder(x, n, s)
            p = p + m.ctc_head(mem[:, : int(enc_len[0])]).float().softmax(-1)[0]
        lp = torch.log(p / len(models) + 1e-9)
        if lp.shape[-1] > 512:  # large alphabet (Chinese): keep the top 32 per frame, not (T, 7369) floats
            v, i = lp.topk(32, dim=-1)
            out.append((sid, label, (v.cpu().numpy().astype(np.float32), i.cpu().numpy().astype(np.int32))))
        else:
            out.append((sid, label, lp.cpu().numpy()))
    return vocab, out


def _init(lm, itos):
    global LM, ITOS
    LM, ITOS = lm, itos


def _decode(args):
    lp, alpha, beta, beam = args
    return ctc_beam_lm(lp, ITOS, LM if alpha else None, alpha, beta, beam)


def decode(items, alpha, beta, beam, workers):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(LM, ITOS)) as ex:
        hyps = list(ex.map(_decode, [(lp, alpha, beta, beam) for _, _, lp in items], chunksize=8))
    return [(lab, h) for (_, lab, _), h in zip(items, hyps)], hyps


def main() -> None:
    global LM, ITOS
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--tune-split", required=True)
    ap.add_argument("--tune-ids", default="")
    ap.add_argument("--tests", required=True)
    ap.add_argument("--train-splits", default="", help="labels added to the LM text")
    ap.add_argument("--text", default="")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--text-chars", type=int, default=0, help="use only this many characters of --text (memory)")
    ap.add_argument("--max-entries", type=int, default=500000)
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--tune-lines", type=int, default=500)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = a.runs.split(",")
    ids = Path(a.tune_ids).read_text().split() if a.tune_ids else None
    t0 = time.time()
    vocab, tune = ctc_logprobs(runs, CachedSplit(Path(a.cache) / a.tune_split), ids, device)
    tests = {s: ctc_logprobs(runs, CachedSplit(Path(a.cache) / s), None, device)[1] for s in a.tests.split(",")}
    ITOS = [t if len(t) == 1 else "\x00" for t in vocab.itos]  # special tokens never win
    print(json.dumps({"logprobs_s": round(time.time() - t0)}), flush=True)
    lines = []
    for sp in filter(None, a.train_splits.split(",")):
        lines += [m["label"] for m in CachedSplit(Path(a.cache) / sp).meta]
    if a.text:
        n = 0
        for t in Path(a.text).read_text(encoding="utf-8").splitlines():
            if a.text_chars and n >= a.text_chars:
                break
            lines.append(t); n += len(t)
    LM = CharNgram(a.order).train(lines, {c for c in ITOS if c != "\x00"})
    full = LM.size(); LM.prune(a.max_entries)
    print(json.dumps({"lm_lines": len(lines), "lm_entries_full": full, "lm_entries": LM.size()}), flush=True)
    sub = tune[: a.tune_lines]
    tuning = []
    for alpha, beta in itertools.product((0.0, 0.2, 0.4, 0.7, 1.0), (0.0, 0.5, 1.0, 2.0)):
        if alpha == 0.0 and beta != 0.0:
            continue
        pairs, _ = decode(sub, alpha, beta, 8, a.workers)
        tuning.append({"alpha": alpha, "beta": beta, **rates(pairs)})
        print(json.dumps(tuning[-1]), flush=True)
    best = min(tuning, key=lambda x: x["cer"])
    final = {"runs": a.runs, "tuning": tuning, "chosen": {"alpha": best["alpha"], "beta": best["beta"]},
             "lm_order": a.order, "lm_entries": LM.size(), "beam": a.beam}
    for name, (al, be) in (("no_lm", (0.0, 0.0)), ("lm", (best["alpha"], best["beta"]))):
        final[name] = {}
        for s, items in tests.items():
            pairs, hyps = decode(items, al, be, a.beam, a.workers)
            final[name][s] = rates(pairs)
            with open(out / f"{name}_{s.replace('/', '_')}.preds.jsonl", "w", encoding="utf-8") as fh:
                for (sid, lab, _), h in zip(items, hyps):
                    fh.write(json.dumps({"id": sid, "ref": lab, "hyp": h}, ensure_ascii=False) + "\n")
        print(json.dumps({name: final[name]}, ensure_ascii=False), flush=True)
    (out / "results.json").write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
