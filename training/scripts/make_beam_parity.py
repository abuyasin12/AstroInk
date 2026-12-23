"""Expected outputs of ensemble beam search (+ LM rescoring) for the TypeScript parity test.

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/make_beam_parity.py OUT_DIR PARITY_JSON \\
        --models A/best.pt,B/best.pt [--lm LM/best.pt --lm-weight 0.3 --len-bonus 0.3] [--beam 4]
Reads the inks of an existing parity.json (make_onnx_parity.py), decodes them with
decode() of decode_experiments.py and writes OUT_DIR/parity_beam.json with the settings and
the tokens per case. The inks come from a dataset: keep the output in runs/ (not in git).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training" / "scripts"))
import decode_experiments as dx  # noqa: E402
from asterink_ml.lm import LMConfig, TokenLM  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("parity")
    ap.add_argument("--models", required=True)
    ap.add_argument("--lm", default="")
    ap.add_argument("--lm-weight", type=float, default=0.0)
    ap.add_argument("--len-bonus", type=float, default=0.0)
    ap.add_argument("--beam", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(4)
    models = [dx.load_model(p) for p in a.models.split(",")]
    lm = None
    if a.lm:
        st = torch.load(a.lm, map_location="cpu")
        lm = TokenLM(LMConfig(**st["config"])).eval()
        lm.load_state_dict(st["model"])
    cases = json.loads(Path(a.parity).read_text(encoding="utf-8"))
    out = []
    for c in cases:
        strokes = [np.asarray(s, dtype=np.float64) for s in c["strokes"]]
        feats, stroke = normalize(strokes)
        x = torch.from_numpy(feats).unsqueeze(0)
        ids = dx.decode(models, [1.0 / len(models)] * len(models), x, torch.tensor([len(feats)]),
                        torch.from_numpy(stroke.astype(np.int64)).unsqueeze(0), a.beam, None, lm, a.lm_weight, 0.0,
                        len_bonus=a.len_bonus, lm_rescore=lm is not None)
        out.append({"id": c["id"], "tokens": ids})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "parity_beam.json").write_text(json.dumps(
        {"models": a.models, "lm": a.lm, "lm_weight": a.lm_weight, "len_bonus": a.len_bonus, "beam": a.beam,
         "cases": out}, indent=0), encoding="utf-8")
    print({"cases": len(out)})


if __name__ == "__main__":
    main()
