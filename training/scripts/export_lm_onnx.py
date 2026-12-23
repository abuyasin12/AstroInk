"""Export the token language model (asterink_ml/lm.py) to ONNX for n-best rescoring in the browser.

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/export_lm_onnx.py LM_DIR [--opset 17]
Reads LM_DIR/best.pt, writes LM_DIR/onnx/lm.onnx and checks it against PyTorch.
Graph: tokens (B, L) int64 [BOS + tokens, padded] -> logprobs (B, L, V): next-token
log-probabilities after every prefix (the TypeScript side sums the ones of the sequence + EOS).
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
from asterink_ml.lm import LMConfig, TokenLM  # noqa: E402


class Graph(torch.nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, tokens):
        return self.lm(tokens)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lm_dir")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    d = Path(a.lm_dir)
    st = torch.load(d / "best.pt", map_location="cpu")
    lm = TokenLM(LMConfig(**st["config"])).eval()
    lm.load_state_dict(st["model"])
    out = d / "onnx"
    out.mkdir(exist_ok=True)
    g = Graph(lm).eval()
    ex = torch.randint(5, lm.cfg.vocab_size, (2, 7))
    torch.onnx.export(g, (ex,), out / "lm.onnx", input_names=["tokens"], output_names=["logprobs"],
                      dynamic_axes={"tokens": {0: "B", 1: "L"}, "logprobs": {0: "B", 1: "L"}},
                      opset_version=a.opset, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "lm.onnx"), providers=["CPUExecutionProvider"])
    test = torch.randint(5, lm.cfg.vocab_size, (3, 11))
    ref = g(test).detach().numpy()
    got = sess.run(None, {"tokens": test.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    info = {"max_abs_diff": diff, "bytes": (out / "lm.onnx").stat().st_size, "config": st["config"],
            "valid_ppl": st.get("valid_ppl"), "sources": st.get("sources")}
    (out / "export.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))
    assert diff < 1e-3, diff


if __name__ == "__main__":
    main()
