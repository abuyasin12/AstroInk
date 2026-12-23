"""Token-level LaTeX language model for shallow fusion / n-best rescoring.

USTC-iFLYTEK (CROHME 2019 winner) combined its encoder-decoders with a single-layer RNN
language model trained on LaTeX text (NTCIR-12 MathIR). The decoder of our recognizer is
already a conditional language model of the training labels; an external LM only adds
something when it sees *more* formulas than the recognizer did. Same vocabulary as the
recognizer, so its log-probs can be added per token.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class LMConfig:
    vocab_size: int = 259
    d: int = 256
    hidden: int = 512
    layers: int = 1
    dropout: float = 0.2
    pad_id: int = 1
    bos_id: int = 2
    eos_id: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


class TokenLM(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab_size, c.d, padding_idx=c.pad_id)
        self.rnn = nn.LSTM(c.d, c.hidden, c.layers, batch_first=True,
                           dropout=c.dropout if c.layers > 1 else 0.0)
        self.drop = nn.Dropout(c.dropout)
        self.out = nn.Linear(c.hidden, c.vocab_size)

    def forward(self, tokens: torch.Tensor, state=None):
        """tokens: (B, L) -> log-probs (B, L, V) of the next token, new state."""
        h, state = self.rnn(self.drop(self.emb(tokens)), state)
        return self.out(self.drop(h)).log_softmax(-1), state

    @torch.no_grad()
    def score_prefixes(self, prefixes: list[list[int]]) -> torch.Tensor:
        """Next-token log-probs after BOS + prefix, for several prefixes. Returns (B, V)."""
        c = self.cfg
        L = max(len(p) for p in prefixes) + 1
        inp = torch.full((len(prefixes), L), c.pad_id, dtype=torch.long)
        last = []
        for b, p in enumerate(prefixes):
            inp[b, : len(p) + 1] = torch.tensor([c.bos_id] + p)
            last.append(len(p))
        lp, _ = self(inp.to(self.out.weight.device))
        return lp[torch.arange(len(prefixes)), torch.tensor(last)]
