"""Evaluate a checkpoint on a cached split.

Usage (from repository root):
    python training/scripts/evaluate.py RUN_DIR SPLIT [--ids FILE] [--ckpt best.pt] [--limit N]
    e.g. python training/scripts/evaluate.py runs/nc-v1 mathwriting/test
Writes RUN_DIR/eval_<split>.json (scores) and RUN_DIR/preds_<split>.jsonl.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))

from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.data import InkDataset  # noqa: E402
import time  # noqa: E402

from asterink_ml.decode import joint_beam_search, rescore_search  # noqa: E402
from asterink_ml.metrics import score  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402
from train import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("split")
    ap.add_argument("--ids")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--beam", type=int, default=0, help="also run joint CTC/attention beam search (B13)")
    ap.add_argument("--ctc-weight", type=float, default=0.3)
    ap.add_argument("--mode", choices=("joint", "rescore", "rescore-greedy"), default="joint",
                    help="joint: one-pass CTC/attention beam (B13); rescore: CTC prefix beam + one decoder pass (B16)")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    run = Path(a.run)
    vocab = Vocab.load(run / "vocab.json")
    state = torch.load(run / a.ckpt, map_location=a.device)
    model = InkRecognizer(ModelConfig(**state["config"])).to(a.device)
    model.load_state_dict(state["model"])
    split = CachedSplit(Path(a.cache) / a.split)
    keep = set(Path(a.ids).read_text().split()) if a.ids else None
    idx = [i for i, m in enumerate(split.meta) if keep is None or m["id"] in keep]
    ds = InkDataset(split, vocab, idx, max_points=100000, max_tokens=10000)
    model.eval()
    sa, sc, preds = evaluate(model, ds, vocab, torch.device(a.device), limit=a.limit or None)
    model.eval()  # train.evaluate() switches back to training mode (dropout on) when it returns
    tag = a.split.replace("/", "_")
    result = {"split": a.split, "ckpt": a.ckpt, "step": state.get("step"), "track": state.get("track"),
              "skipped_empty": len(idx) - len(ds), "att": sa.as_dict(30), "ctc": sc.as_dict(30)}
    if a.beam:
        pairs, seconds = [], 0.0
        by_id = {p["id"]: p for p in preds}
        n = min(len(ds), a.limit or len(ds))
        for k in range(n):
            feats, stroke, _, label, sid = ds.get(k)
            x = torch.from_numpy(feats).unsqueeze(0).to(a.device)
            extra = {"add_greedy": True} if a.mode == "rescore-greedy" else {}
            search = joint_beam_search if a.mode == "joint" else rescore_search
            t0 = time.perf_counter()
            ids = search(model, x, torch.tensor([len(feats)], device=a.device),
                         torch.from_numpy(stroke).unsqueeze(0).to(a.device),
                         beam=a.beam, ctc_weight=a.ctc_weight, **extra)
            seconds += time.perf_counter() - t0
            hyp = vocab.decode(ids)
            by_id[sid]["joint"] = hyp
            pairs.append((label, hyp))
        result["joint"] = score(pairs).as_dict(30)
        result["joint"].update(beam=a.beam, ctc_weight=a.ctc_weight, mode=a.mode,
                               ms_per_formula=round(1000 * seconds / max(n, 1), 1))
    (run / f"eval_{tag}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(run / f"preds_{tag}.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("split", "step", "track")}),
          {"att_cer": result["att"]["cer"], "att_exprate": result["att"]["exprate"],
           "ctc_cer": result["ctc"]["cer"], "ctc_exprate": result["ctc"]["exprate"], "n": result["att"]["n"]},
          {k: result["joint"][k] for k in ("mode", "cer", "exprate", "ms_per_formula")} if a.beam else "")


if __name__ == "__main__":
    main()
