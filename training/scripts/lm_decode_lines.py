"""Decode the line-image recognizers with an ensemble and a character LM (2026-11-14).

1. Every model (--runs, each RUN/best.pt) computes CTC log-probs for the dev and test lines. The
   models may have different alphabets (e.g. with and without Muharaf): their per-frame
   probabilities are mapped onto the union alphabet and averaged (same image, same frames).
2. A character n-gram LM (asterink_ml.charlm) is trained on --text plus the training labels.
3. alpha (LM weight) and beta (per-character bonus) are chosen on the dev sets only (a subset of
   --tune-lines lines per dev set, beam 8); then dev and test are decoded with beam --beam.
Metrics as train_arabic.py (KITAB normalisation for Arabic, raw text for Latin script).

    python training/scripts/lm_decode_lines.py --script arabic --cache data/cache/arabic2 \
        --runs runs/opt/arabic-mu,runs/opt/arabic --sets "...;okhatt_dev,khatt_val;okhatt_test,..." \
        --text data/lm/ar.txt --out runs/opt/arabic-lm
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
import train_arabic as TA  # noqa: E402
from asterink_ml.arabic import LineRecognizer, visual_order  # noqa: E402
from asterink_ml.charlm import CharNgram, ctc_beam_lm  # noqa: E402

LM = None
ITOS: list = []


@torch.no_grad()
def logprobs(run: Path, data, device, width_sum=40000):
    st = torch.load(run / "best.pt", map_location=device)
    itos = st["itos"]
    model = LineRecognizer(len(itos), hidden=st.get("hidden", 256)).to(device).eval()
    model.load_state_dict(st["model"])
    stoi = {c: i for i, c in enumerate(itos)}
    batches = TA.make_batches(data, width_sum, False, None)
    out = {}
    for x, lens, _, _, _, idx in torch.utils.data.DataLoader(TA.Batches(data, stoi, batches, False), batch_size=None,
                                                            num_workers=4):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = model(x.to(device)).float().cpu().numpy()
        for b, i in enumerate(idx):
            out[i] = lp[b, : int(lens[b])]
    return itos, [out[i] for i in range(len(data))]


def merge(per_model, itos_list):
    union = ["<blank>"] + sorted({c for it in itos_list for c in it[1:]})
    pos = {c: i for i, c in enumerate(union)}
    merged = []
    for k in range(len(per_model[0])):
        acc = None
        for lps, it in zip(per_model, itos_list):
            p = np.full((lps[k].shape[0], len(union)), 1e-8, np.float64)
            p[:, [pos[c] for c in it]] += np.exp(lps[k])
            acc = p if acc is None else acc + p
        merged.append(np.log(acc / len(per_model)).astype(np.float32))
    return union, merged


def _init(lm, itos):
    global LM, ITOS
    LM, ITOS = lm, itos


def _decode(args):
    lp, alpha, beta, beam = args
    s = ctc_beam_lm(lp, ITOS, LM if alpha else None, alpha, beta, beam)
    return visual_order(s) if TA.RTL else s


def decode_all(lps, alpha, beta, beam, workers):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(LM, ITOS)) as ex:
        return list(ex.map(_decode, [(lp, alpha, beta, beam) for lp in lps], chunksize=8))


def main() -> None:
    global LM, ITOS
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", choices=("arabic", "latin"), required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated run dirs (best.pt)")
    ap.add_argument("--sets", required=True, help="train;dev;test")
    ap.add_argument("--text", default="")
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--text-chars", type=int, default=0, help="use only this many characters of --text (memory)")
    ap.add_argument("--max-entries", type=int, default=500000, help="LM size budget (browser: ~8 bytes each)")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--tune-lines", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    TA.RTL = a.script == "arabic"
    train_s, dev_s, test_s = (tuple(x for x in p.split(",") if x) for p in a.sets.split(";"))
    cache, out = Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {s: TA.load(cache, s) for s in dev_s + test_s}
    t0 = time.time()
    lps = {}
    runs = [Path(r) for r in a.runs.split(",")]
    for s, d in sets.items():
        per, its = [], []
        for r in runs:
            it, lp = logprobs(r, d, device)
            per.append(lp); its.append(it)
        ITOS, lps[s] = merge(per, its)
    print(json.dumps({"logprobs_s": round(time.time() - t0)}), flush=True)
    lines = [m["text"] for s in train_s for _, m in TA.load(cache, s)]
    if a.text:
        n = 0
        for t in Path(a.text).read_text(encoding="utf-8").splitlines():
            if a.text_chars and n >= a.text_chars:
                break
            lines.append(t); n += len(t)
    t0 = time.time()
    LM = CharNgram(a.order).train(lines, set(ITOS[1:]) | {" "})
    full = LM.size()
    LM.prune(a.max_entries)
    print(json.dumps({"lm_lines": len(lines), "lm_s": round(time.time() - t0), "lm_entries_full": full,
                      "lm_entries": LM.size()}), flush=True)

    def score(names, alpha, beta, beam, limit=None):
        res = {}
        for s in names:
            d = sets[s][:limit] if limit else sets[s]
            hyps = decode_all(lps[s][:len(d)], alpha, beta, beam, a.workers)
            res[s] = TA.report(d, hyps)
        return res

    grid = list(itertools.product((0.0, 0.3, 0.5, 0.8, 1.2), (0.0, 0.5, 1.0, 2.0)))
    tuning = []
    for alpha, beta in grid:
        if alpha == 0.0 and beta != 0.0:
            continue
        r = score(dev_s, alpha, beta, 8, a.tune_lines)
        sc = float(np.mean([v["kitab"]["cer"] for v in r.values()]))
        tuning.append({"alpha": alpha, "beta": beta, "dev_cer": round(sc, 4)})
        print(json.dumps(tuning[-1]), flush=True)
    best = min(tuning, key=lambda x: x["dev_cer"])
    final = {"runs": a.runs, "tuning": tuning, "chosen": best, "beam": a.beam, "lm_order": a.order,
             "lm_entries": LM.size()}
    for name, (alpha, beta) in (("greedy_like", (0.0, 0.0)), ("lm", (best["alpha"], best["beta"]))):
        final[name] = score(dev_s + test_s, alpha, beta, a.beam)
        print(json.dumps({name: {s: v["kitab"] for s, v in final[name].items()}}, ensure_ascii=False), flush=True)
    (out / "results.json").write_text(json.dumps(final, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
