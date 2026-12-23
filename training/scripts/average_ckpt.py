"""Average the weights of several checkpoints of one run (checkpoint averaging).

Usage:
    python training/scripts/average_ckpt.py OUT.pt CKPT [CKPT ...]
e.g. the last 4 snapshots: ... average_ckpt.py runs/opt/ctl/avg4.pt $(ls runs/opt/ctl/snapshots/*.pt | tail -n 4)
Averaging nearby points of one training run usually generalises slightly better than the
last point alone; the result has the same size and speed as a single model.
"""
import sys

import torch

out, paths = sys.argv[1], sys.argv[2:]
states = [torch.load(p, map_location="cpu") for p in paths]
avg = {}
for k, v in states[0]["model"].items():
    if v.is_floating_point():
        avg[k] = sum(s["model"][k].float() for s in states) / len(states)
        avg[k] = avg[k].to(v.dtype)
    else:
        avg[k] = v
torch.save({**states[0], "model": avg, "averaged": paths}, out)
print({"out": out, "n": len(paths)})
