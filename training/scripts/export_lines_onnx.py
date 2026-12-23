"""Export a line-image recognizer (asterink_ml/arabic.py: CNN + BiLSTM + CTC) to ONNX for the browser.

    python training/scripts/export_lines_onnx.py RUN_DIR [--ckpt best.pt]
Writes RUN_DIR/onnx/lines.onnx (fp32), lines.int8.onnx (dynamic int8 quantisation), itos.json and
export.json (sizes, max differences against PyTorch on lines of other widths than the export
example, greedy-output agreement).

Which file for the browser (measured 2026-11-14, onnxruntime-web WASM, 616 px Arabic line):
fp32 389 ms (1 thread) / 216 ms (4 threads); dynamic int8 2,032 / 828 ms -- int8 convolutions are
slow in WASM. And int8 LSTM weights broke the Arabic model (60% CER), while the French one survived.
So ship lines.onnx (fp32, ~33 MB); use eval_lines_onnx.py before choosing anything else.

Graph: image (B, 1, 64, W) f32, ink = 1, W a multiple of 4 -> logprobs (B, W/4, V).
The app draws the user's ink as a 64 px high line image (asterink_ml.arabic.prepare_image:
crop, scale, and for Arabic script mirror), runs this graph and decodes CTC, with or without the
character LM (asterink_ml.charlm, exported by export_charlm.py).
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
from asterink_ml.arabic import LineRecognizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    run = Path(a.run)
    st = torch.load(run / a.ckpt, map_location="cpu")
    itos = st["itos"]
    model = LineRecognizer(len(itos), hidden=st.get("hidden", 256)).eval()
    model.load_state_dict(st["model"])
    out = run / "onnx"
    out.mkdir(exist_ok=True)
    x = torch.rand(1, 1, 64, 400)
    torch.onnx.export(model, x, out / "lines.onnx", input_names=["image"], output_names=["logprobs"],
                      dynamic_axes={"image": {0: "B", 3: "W"}, "logprobs": {0: "B", 1: "T"}},
                      opset_version=a.opset, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(out / "lines.onnx"), str(out / "lines.int8.onnx"), weight_type=QuantType.QInt8)
    import onnxruntime as ort
    rep = {"params": sum(p.numel() for p in model.parameters()), "vocab": len(itos), "track": st.get("track")}
    rng = np.random.default_rng(0)
    for name in ("lines.onnx", "lines.int8.onnx"):
        sess = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"])
        diffs, agree = [], 0
        for w in (128, 512, 1200):
            img = (rng.random((2, 1, 64, w)) > 0.85).astype(np.float32)
            ref = model(torch.from_numpy(img)).detach().numpy()
            got = sess.run(None, {"image": img})[0]
            diffs.append(float(np.abs(ref - got).max()))
            agree += int((ref.argmax(-1) == got.argmax(-1)).mean() > 0.99)
        rep[name] = {"mb": round((out / name).stat().st_size / 1e6, 2), "max_diff": max(diffs),
                     "argmax_agree_widths": f"{agree}/3"}
    (out / "itos.json").write_text(json.dumps(itos, ensure_ascii=False), encoding="utf-8")
    (out / "export.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
