"""Dynamic int8 quantization of an exported model (weights int8, activations float).

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/quantize_onnx.py RUN_DIR
Reads RUN/onnx/{encoder,decoder}.onnx and writes RUN/onnx-int8/ with the same file names,
plus vocab.json and parity.json copies, so test/onnxModel.test.ts can run on it
(ASTERINK_ONNX_DIR=RUN/onnx-int8).

Kept in fp32 (2026-11-14): Conv nodes and MatMuls on the 7 input features. Quantising those cost
the Chinese text encoder 10.9% -> 16.7% CER (ICDAR 2013, 400 lines, greedy CTC); without them the
int8 encoder matches fp32 (10.91% vs 10.87%) at 32 MB instead of 95 MB. Per-channel weights.
"""
import json
import shutil
import sys
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

run = Path(sys.argv[1])
src, dst = run / "onnx", run / "onnx-int8"
dst.mkdir(exist_ok=True)
sizes = {}
def sensitive(path):
    import onnx
    m = onnx.load(str(path))
    shape = {i.name: tuple(i.dims) for i in m.graph.initializer}
    out = []
    for n in m.graph.node:
        dims = [d for i in n.input if i in shape for d in shape[i]]
        if n.op_type == "Conv" or (n.op_type in ("MatMul", "Gemm") and 7 in dims):
            out.append(n.name)
    return out


for name in ("encoder.onnx", "decoder.onnx"):
    quantize_dynamic(src / name, dst / name, weight_type=QuantType.QInt8, per_channel=True,
                     nodes_to_exclude=sensitive(src / name))
    sizes[name] = {"fp32": (src / name).stat().st_size, "int8": (dst / name).stat().st_size}
for extra in ("vocab.json", "parity.json", "export.json"):
    if (src / extra).exists():
        shutil.copy(src / extra, dst / extra)
print(json.dumps(sizes))
