"""Decoding experiments on CPU: model ensembles, grammar constraints, LM fusion, R2L rescoring.

Usage (from repository root), e.g.
    training/.venv/Scripts/python training/scripts/decode_experiments.py --name ens \\
        --models runs/pod/nc-v1/best.pt,runs/pod/nc-v2/best.pt --beam 4 --grammar --limit 1000
Scores on valid-unseen by default (never tune on the test split). Writes runs/exp/<name>.json
and runs/exp/<name>.preds.jsonl.

Per step the next-token log-probs of all models are averaged (weights --weights); an LM adds
--lm-weight * log p_lm; the grammar (asterink_ml/grammar.py) removes candidates that would
make the LaTeX structurally invalid. --beam 1 is greedy.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.data import InkDataset  # noqa: E402
from asterink_ml.grammar import State, load_grammar  # noqa: E402
from asterink_ml.lm import LMConfig, TokenLM  # noqa: E402
from asterink_ml.metrics import score  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402


DEVICE = torch.device("cpu")


def load_model(path: str):
    st = torch.load(path, map_location="cpu")
    m = InkRecognizer(ModelConfig(**st["config"]))
    m.load_state_dict(st["model"])
    return m.eval().to(DEVICE)


@torch.no_grad()
def decode(models, weights, x, length, stroke, beam, grammar, lm, lm_weight, len_alpha, r2l=None, r2l_weight=0.0,
           cands=16, len_bonus=0.0, lm_rescore=False):
    c = models[0].cfg
    x, length, stroke = x.to(DEVICE), length.to(DEVICE), stroke.to(DEVICE)
    enc = []
    for m in models:
        mem, mask, enc_len, _ = m.encoder(x, length, stroke)
        T = int(enc_len[0])
        enc.append((mem[:, :T], mask[:, :T]))
    max_len = min(T + 2, models[0].decoder.pe.shape[0] - 2)  # runaway decoding must not pass the positions
    eos = c.eos_id
    banned = torch.tensor([0, c.pad_id, c.bos_id])
    # hyp: (tokens, score, grammar state)
    hyps = [([], 0.0, State())]
    finished = []
    stale = 0
    for _ in range(max_len):
        ys = torch.tensor([[c.bos_id] + h[0] for h in hyps], device=DEVICE)
        lp = 0
        for m, w, (mem, mask) in zip(models, weights, enc):
            out = m.decoder(ys, mem.expand(len(hyps), -1, -1), mask.expand(len(hyps), -1))[:, -1]
            lp = lp + w * out.float().log_softmax(-1)
        lp = lp.cpu()
        if lm is not None and lm_weight and not lm_rescore:
            lp = lp + lm_weight * lm.score_prefixes([h[0] for h in hyps]).cpu()
        lp[:, banned] = -1e9
        new = []
        for i, (toks, sc, gs) in enumerate(hyps):
            order = lp[i].topk(cands).indices.tolist()
            taken = 0
            for tok in order:
                if tok == eos:
                    if grammar is None or grammar.can_end(gs):
                        finished.append((toks, sc + float(lp[i, eos])))
                    continue
                ns = grammar.step(gs, tok) if grammar is not None else gs
                if not ns.ok:
                    continue
                new.append((toks + [tok], sc + float(lp[i, tok]) + len_bonus, ns))
                taken += 1
                if taken >= beam:
                    break
            if grammar is not None and taken == 0 and not finished:
                # every top candidate is invalid: look further down this hypothesis' list
                for tok in lp[i].argsort(descending=True).tolist()[cands:]:
                    ns = grammar.step(gs, tok) if tok != eos else gs
                    if tok == eos:
                        if grammar.can_end(gs):
                            finished.append((toks, sc + float(lp[i, eos])))
                            break
                        continue
                    if ns.ok:
                        new.append((toks + [tok], sc + float(lp[i, tok]) + len_bonus, ns))
                        break
        if not new:
            break
        new.sort(key=lambda h: h[1], reverse=True)
        hyps = new[:beam]
        if finished:
            best_done = max(norm(s, len(t), len_alpha) for t, s in finished)
            # scores only decrease when extending; with length normalisation this is a heuristic
            behind = all(norm(h[1], len(h[0]) + 1, len_alpha) < best_done for h in hyps)
            if behind and len_alpha == 0 and len_bonus <= 0:
                break
            # With a length bonus or normalisation, scores can rise again: stop after 3
            # consecutive steps in which no open hypothesis beats the best finished one.
            stale = stale + 1 if behind else 0
            if stale >= 3:
                break
            if beam == 1:
                break
    if not finished:
        finished = [(h[0], h[1]) for h in hyps]
    if lm is not None and lm_weight and lm_rescore and len(finished) > 1:
        # n-best rescoring: the LM only reorders complete candidates found without it
        finished = sorted(finished, key=lambda z: -z[1])[: 2 * beam]
        ls = lm_seq_scores(lm, [t for t, _ in finished])
        finished = [(t, s + lm_weight * l + len_bonus * len(t)) for (t, s), l in zip(finished, ls)]
    if r2l is not None and r2l_weight and len(finished) > 1:
        finished = sorted(finished, key=lambda z: -norm(z[1], len(z[0]), len_alpha))[:beam]
        rs = r2l_scores(r2l, x, length, stroke, [t for t, _ in finished])
        finished = [(t, (1 - r2l_weight) * s + r2l_weight * r) for (t, s), r in zip(finished, rs)]
    return max(finished, key=lambda z: norm(z[1], len(z[0]), len_alpha))[0]


@torch.no_grad()
def lm_seq_scores(lm, seqs):
    """log P_lm(seq + EOS) for complete sequences."""
    c = lm.cfg
    L = max(len(q) for q in seqs) + 1
    inp = torch.full((len(seqs), L), c.pad_id, dtype=torch.long)
    tgt = torch.full((len(seqs), L), c.pad_id, dtype=torch.long)
    for b, q in enumerate(seqs):
        inp[b, : len(q) + 1] = torch.tensor([c.bos_id] + q)
        tgt[b, : len(q) + 1] = torch.tensor(q + [c.eos_id])
    lp, _ = lm(inp.to(DEVICE))
    tok = lp.float().cpu().gather(-1, tgt.unsqueeze(-1)).squeeze(-1).masked_fill(tgt == c.pad_id, 0.0)
    return tok.sum(-1).tolist()


def norm(s: float, n: int, alpha: float) -> float:
    return s / ((n + 1) ** alpha) if alpha else s


@torch.no_grad()
def r2l_scores(model, x, length, stroke, seqs):
    """log P(reversed seq + EOS) under a right-to-left trained model (same architecture)."""
    from asterink_ml.decode import attention_scores
    mem, mask, enc_len, _ = model.encoder(x.to(DEVICE), length.to(DEVICE), stroke.to(DEVICE))
    T = int(enc_len[0])
    return attention_scores(model, mem[:, :T], mask[:, :T], [list(reversed(s)) for s in seqs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--models", required=True, help="comma-separated checkpoint paths (same vocab)")
    ap.add_argument("--weights", default="", help="comma-separated, default equal")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--grammar", action="store_true")
    ap.add_argument("--rules", default=str(ROOT / "analysis" / "grammar" / "rules.json"))
    ap.add_argument("--lm", default="")
    ap.add_argument("--lm-weight", type=float, default=0.0)
    ap.add_argument("--r2l", default="", help="checkpoint of a right-to-left model for n-best rescoring")
    ap.add_argument("--r2l-weight", type=float, default=0.0)
    ap.add_argument("--len-alpha", type=float, default=0.0)
    ap.add_argument("--lm-rescore", action="store_true", help="apply the LM to the final n-best only")
    ap.add_argument("--len-bonus", type=float, default=0.0, help="score added per output token (LM fusion)")
    ap.add_argument("--split", default="mathwriting/valid")
    ap.add_argument("--ids", default=str(ROOT / "analysis" / "mathwriting" / "valid_unseen_ids.txt"))
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    global DEVICE
    DEVICE = torch.device(a.device)

    paths = a.models.split(",")
    models = [load_model(p) for p in paths]
    weights = [float(w) for w in a.weights.split(",")] if a.weights else [1.0 / len(models)] * len(models)
    vocab = Vocab.load(Path(paths[0]).parent / "vocab.json")
    grammar = load_grammar(a.rules, vocab.itos) if a.grammar else None
    lm = None
    if a.lm:
        st = torch.load(a.lm, map_location="cpu")
        lm = TokenLM(LMConfig(**st["config"]))
        lm.load_state_dict(st["model"])
        lm.eval()
        lm.to(DEVICE)
    r2l = load_model(a.r2l) if a.r2l else None

    split = CachedSplit(Path(a.cache) / a.split)
    keep = set(Path(a.ids).read_text().split()) if a.ids else None
    idx = [i for i, m in enumerate(split.meta) if keep is None or m["id"] in keep]
    ds = InkDataset(split, vocab, idx, max_points=100000, max_tokens=10000)
    n = min(len(ds), a.offset + a.limit) if a.limit else len(ds)
    out = ROOT / "runs" / "exp"
    out.mkdir(parents=True, exist_ok=True)
    pairs, preds, t0 = [], [], time.perf_counter()
    for k in range(a.offset, n):
        feats, stroke, _, label, sid = ds.get(k)
        x = torch.from_numpy(feats).unsqueeze(0)
        ids = decode(models, weights, x, torch.tensor([len(feats)]), torch.from_numpy(stroke).unsqueeze(0),
                     a.beam, grammar, lm, a.lm_weight, a.len_alpha, r2l, a.r2l_weight, len_bonus=a.len_bonus, lm_rescore=a.lm_rescore)
        hyp = vocab.decode(ids)
        pairs.append((label, hyp))
        preds.append({"id": sid, "ref": label, "hyp": hyp})
    sec = time.perf_counter() - t0
    sc = score(pairs).as_dict(20)
    res = {"name": a.name, "args": vars(a), "cer": sc["cer"], "exprate": sc["exprate"], "n": sc["n"],
           "ms_per_formula": round(1000 * sec / max(len(pairs), 1), 1), "score": sc}
    (out / f"{a.name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / f"{a.name}.preds.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("name", "cer", "exprate", "n", "ms_per_formula")}))


if __name__ == "__main__":
    main()
