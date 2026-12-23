"""Token vocabulary for LaTeX labels (MathWriting tokenization, see tokens.py)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .tokens import tokenize

BLANK, PAD, BOS, EOS, UNK = "<blank>", "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (BLANK, PAD, BOS, EOS, UNK)  # BLANK must be id 0 (CTC convention)


class Vocab:
    def __init__(self, tokens: Iterable[str]):
        self.itos = list(SPECIALS) + sorted(set(tokens) - set(SPECIALS))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.blank, self.pad, self.bos, self.eos, self.unk = (self.stoi[s] for s in SPECIALS)

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_labels(cls, labels: Iterable[str]) -> "Vocab":
        return cls(t for lab in labels for t in tokenize(lab))

    def encode(self, label: str) -> list[int]:
        return [self.stoi.get(t, self.unk) for t in tokenize(label)]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos:
                break
            if i in (self.blank, self.pad, self.bos):
                continue
            out.append(self.itos[i])
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False, indent=0), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        v = cls([])
        v.itos = json.loads(Path(path).read_text(encoding="utf-8"))
        v.stoi = {t: i for i, t in enumerate(v.itos)}
        v.blank, v.pad, v.bos, v.eos, v.unk = (v.stoi[s] for s in SPECIALS)
        return v
