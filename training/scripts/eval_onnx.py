"""Greedy-decoding accuracy and speed of exported ONNX graphs (e.g. fp32 vs int8).

Usage (from repository root):
    training/.venv/Scripts/python training/scripts/eval_onnx.py ONNX_DIR SPLIT IDS_FILE [N]
e.g. ... eval_onnx.py runs/pod/nc-v1/onnx-int8 mathwriting/valid analysis/mathwriting/valid_unseen_ids.txt 300
Uses the preprocessed cache (data/cache/SPLIT), onnxruntime on CPU with one thread.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit  # noqa: E402
from asterink_ml.metrics import score  # noqa: E402

onnx_dir, split, ids_file = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
vocab = json.loads((onnx_dir / "vocab.json").read_text(encoding="utf-8"))
bos, eos = vocab.index("<bos>"), vocab.index("<eos>")
specials = {"<blank>", "<pad>", "<bos>", "<eos>", "<unk>"}
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
enc = ort.InferenceSession(str(onnx_dir / "encoder.onnx"), so, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(str(onnx_dir / "decoder.onnx"), so, providers=["CPUExecutionProvider"])

data = CachedSplit(ROOT / "data" / "cache" / split)
keep = set(Path(ids_file).read_text().split())
idx = [i for i, m in enumerate(data.meta) if m["id"] in keep][:n]
pairs, t_enc, t_dec = [], 0.0, 0.0
for i in idx:
    s = data[i]
    T = len(s.feats)
    t0 = time.perf_counter()
    mem, _ctc, enc_len, _ss = enc.run(None, {"feats": s.feats[None].astype(np.float32),
                                            "lengths": np.array([T], np.int64),
                                            "stroke": s.stroke.astype(np.int64)[None]})
    t1 = time.perf_counter()
    Tp = mem.shape[1]
    pad = np.zeros((1, Tp), bool); pad[0, int(enc_len[0]):] = True
    toks = [bos]
    for _ in range(min(200, int(enc_len[0]) + 2)):
        lp = dec.run(None, {"tokens": np.array([toks], np.int64), "memory": mem, "memory_pad": pad})[0]
        nxt = int(lp[0, -1].argmax())
        if nxt == eos:
            break
        toks.append(nxt)
    t2 = time.perf_counter()
    t_enc += t1 - t0; t_dec += t2 - t1
    hyp = "".join(vocab[k] for k in toks[1:] if vocab[k] not in specials)
    pairs.append((s.label, hyp))
sc = score(pairs)
print(json.dumps({"dir": str(onnx_dir), "n": len(pairs), "cer": round(sc.cer, 5), "exprate": round(sc.exprate, 4),
                  "ms_encoder": round(1000 * t_enc / len(pairs), 1), "ms_greedy_decoder": round(1000 * t_dec / len(pairs), 1)}))
