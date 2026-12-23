"""Export a checkpoint to ONNX (encoder + decoder) and verify against PyTorch.

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/export_onnx.py RUN_DIR [--ckpt best.pt] [--opset 17]
Writes RUN_DIR/onnx/{encoder,decoder}.onnx, vocab.json and export.json (sizes, max diffs).

Graphs (batch and lengths dynamic):
  encoder: feats (B,T,7) f32, lengths (B) i64, stroke (B,T) i64
           -> memory (B,T',d), ctc_logprobs (B,T',V), enc_lengths (B), stroke_sub (B,T')
  decoder: tokens (B,L) i64 [BOS + tokens], memory (B,T',d), memory_pad (B,T') bool
           -> logprobs (B,L,V): the next-token distribution after every prefix.
One decoder graph serves both decoding modes: the one-pass beam (B13) reads the last
position, rescoring (B16) reads all positions. (A separate step graph would duplicate the
decoder weights in the download.)
Verification uses inputs with other lengths and stroke counts than the export example, so
constants frozen during export show up as differences (the legacy exporter froze the
attention reshape).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402


class EncoderGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, feats, lengths, stroke):
        mem, _pad, enc_len, stroke_sub = self.m.encoder(feats, lengths, stroke)
        return mem, self.m.ctc_head(mem).log_softmax(-1), enc_len, stroke_sub


class DecoderGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, tokens, memory, memory_pad):
        return self.m.decoder(tokens, memory, memory_pad).log_softmax(-1)


def example(T: int, n_strokes: int, B: int = 1, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, T, 7, generator=g)
    stroke = torch.sort(torch.randint(0, n_strokes, (B, T), generator=g), dim=1).values
    lengths = torch.full((B,), T, dtype=torch.long)
    if B > 1:
        lengths[1:] = T - 7
    return feats, lengths, stroke


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "onnx"
    out.mkdir(exist_ok=True)
    for old in out.glob("*.onnx"):
        old.unlink()
    torch.backends.mha.set_fastpath_enabled(False)  # the fused fast path is not exportable

    state = torch.load(run / a.ckpt, map_location="cpu")
    model = InkRecognizer(ModelConfig(**state["config"])).eval()
    model.load_state_dict(state["model"])
    enc, dec = EncoderGraph(model).eval(), DecoderGraph(model).eval()

    feats, lengths, stroke = example(120, 9, B=2)
    with torch.no_grad():
        mem, _, enc_len, _ = enc(feats, lengths, stroke)
    pad = torch.arange(mem.size(1))[None] >= enc_len[:, None]
    tokens = torch.tensor([[model.cfg.bos_id, 5, 7], [model.cfg.bos_id, 9, 9]])

    # torch.export-based exporter with explicit dynamic dimensions.
    Bd, Td, Ld, Tp = (torch.export.Dim(n, min=1, max=m) for n, m in (("B", 64), ("T", 4096), ("L", 512), ("Tp", 2048)))
    torch.onnx.export(enc, (feats, lengths, stroke), out / "encoder.onnx", dynamo=True, opset_version=a.opset,
                      input_names=["feats", "lengths", "stroke"],
                      output_names=["memory", "ctc_logprobs", "enc_lengths", "stroke_sub"],
                      dynamic_shapes={"feats": {0: Bd, 1: Td}, "lengths": {0: Bd}, "stroke": {0: Bd, 1: Td}},
                      external_data=False)
    torch.onnx.export(dec, (tokens, mem, pad), out / "decoder.onnx", dynamo=True, opset_version=a.opset,
                      input_names=["tokens", "memory", "memory_pad"], output_names=["logprobs"],
                      dynamic_shapes={"tokens": {0: Bd, 1: Ld}, "memory": {0: Bd, 1: Tp}, "memory_pad": {0: Bd, 1: Tp}},
                      external_data=False)
    shutil.copy(run / "vocab.json", out / "vocab.json")

    import onnxruntime as ort
    es = ort.InferenceSession(str(out / "encoder.onnx"), providers=["CPUExecutionProvider"])
    ds = ort.InferenceSession(str(out / "decoder.onnx"), providers=["CPUExecutionProvider"])
    diffs = {"encoder_memory": 0.0, "encoder_ctc": 0.0, "decoder": 0.0}
    for k, (T, S, B) in enumerate([(37, 2, 1), (301, 40, 1), (88, 17, 3), (500, 120, 2)]):
        f, l, s = example(T, S, B, seed=k + 1)
        with torch.no_grad():
            t_mem, t_ctc, t_len, t_ss = enc(f, l, s)
        o_mem, o_ctc, o_len, o_ss = es.run(None, {"feats": f.numpy(), "lengths": l.numpy(), "stroke": s.numpy()})
        assert np.array_equal(o_len, t_len.numpy()) and np.array_equal(o_ss, t_ss.numpy())
        valid = np.arange(o_mem.shape[1])[None] < o_len[:, None]
        diffs["encoder_memory"] = max(diffs["encoder_memory"], float(np.abs(o_mem - t_mem.numpy())[valid].max()))
        diffs["encoder_ctc"] = max(diffs["encoder_ctc"], float(np.abs(o_ctc - t_ctc.numpy())[valid].max()))
        p = torch.arange(t_mem.size(1))[None] >= t_len[:, None]
        toks = torch.randint(4, model.cfg.vocab_size, (B, 1 + k * 3))
        toks[:, 0] = model.cfg.bos_id
        with torch.no_grad():
            t_lp = dec(toks, t_mem, p)
        (o_lp,) = ds.run(None, {"tokens": toks.numpy(), "memory": t_mem.numpy(), "memory_pad": p.numpy()})
        diffs["decoder"] = max(diffs["decoder"], float(np.abs(o_lp - t_lp.numpy()).max()))
    sizes = {f.name: f.stat().st_size for f in out.glob("*.onnx")}
    report = {"max_abs_diff": diffs, "bytes": sizes, "params": sum(p.numel() for p in model.parameters()),
              "opset": a.opset, "track": state.get("track"), "step": state.get("step")}
    (out / "export.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    assert max(diffs.values()) < 1e-3, "ONNX output differs from PyTorch"


if __name__ == "__main__":
    main()
