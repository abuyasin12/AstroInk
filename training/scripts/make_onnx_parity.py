"""Write RUN/onnx/parity.json: inks + Python joint-beam tokens + CTC alignment frames, to
check the TypeScript/ONNX decoding path (test/onnxModel.test.ts) against Python.

The inks come from a cached split (e.g. MathWriting, CC BY-NC-SA), so the file stays in
runs/ (ignored by git). Usage (from repository root):
    training/.venv/Scripts/python training/scripts/make_onnx_parity.py RUN SPLIT IDS_FILE [N]
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.decode import ctc_align, joint_beam_search, rescore_search  # noqa: E402
from asterink_ml.inkml import read_inkml  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.preprocess import normalize  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402

run, split, ids_file = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
state = torch.load(run / "best.pt", map_location="cpu")
model = InkRecognizer(ModelConfig(**state["config"])).eval()
model.load_state_dict(state["model"])
vocab = Vocab.load(run / "vocab.json")
src_dir = ROOT / "data/raw/mathwriting-2024" / split.split("/")[-1]
cases = []
for sid in Path(ids_file).read_text().split()[:n]:
    ink = read_inkml(src_dir / f"{sid}.inkml")
    feats, stroke = normalize(ink.strokes)
    x = torch.from_numpy(feats).unsqueeze(0)
    length, st = torch.tensor([len(feats)]), torch.from_numpy(stroke.astype("int64")).unsqueeze(0)
    with torch.no_grad():
        tokens = joint_beam_search(model, x, length, st, beam=8, ctc_weight=0.3)
        tokens_rescore = rescore_search(model, x, length, st, beam=8, ctc_weight=0.3)
        g = model.greedy(x, length, st)[0][0]
        tokens_greedy = g[: g.index(model.cfg.eos_id)] if model.cfg.eos_id in g else g
        mem, _, enc_len, _ = model.encoder(x, length, st)
        lp = model.ctc_head(mem[0, : int(enc_len[0])]).log_softmax(-1)
    cases.append({"id": sid, "label": ink.label,
                  "strokes": [[[float(v) for v in p] for p in s] for s in ink.strokes],
                  "tokens": tokens, "frames": ctc_align(lp, tokens), "latex": vocab.decode(tokens),
                  "tokens_rescore": tokens_rescore, "tokens_greedy": tokens_greedy})
(run / "onnx" / "parity.json").write_text(json.dumps(cases), encoding="utf-8")
print(len(cases), "cases ->", run / "onnx" / "parity.json")
for c in cases[:5]:
    print(c["label"], "->", c["latex"])
