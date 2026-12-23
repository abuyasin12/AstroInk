"""Recognition metrics.

- CER: token-level edit distance summed over the corpus, divided by the total number
  of *reference* tokens (MathWriting definition, arXiv:2404.10690 Section 2.2).
- ExpRate: fraction of expressions whose token sequence equals the reference exactly
  (CROHME "expression recognition rate"). ExpRate<=k allows at most k token edits.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .tokens import tokenize


def edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein alignment. Returns ops (kind, ref_token, hyp_token), kind in sub/del/ins."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1])); j -= 1
    ops.reverse()
    return ops


@dataclass
class Score:
    n: int = 0
    ref_tokens: int = 0
    edits: int = 0
    exact: int = 0
    within1: int = 0
    within2: int = 0
    confusions: Counter = field(default_factory=Counter)

    @property
    def cer(self) -> float:
        return self.edits / self.ref_tokens if self.ref_tokens else 0.0

    @property
    def exprate(self) -> float:
        return self.exact / self.n if self.n else 0.0

    def as_dict(self, top: int = 25) -> dict:
        return {
            "n": self.n,
            "cer": round(self.cer, 5),
            "exprate": round(self.exprate, 5),
            "exprate_le1": round(self.within1 / self.n, 5) if self.n else 0.0,
            "exprate_le2": round(self.within2 / self.n, 5) if self.n else 0.0,
            "top_confusions": [[list(k), v] for k, v in self.confusions.most_common(top)],
        }


def braces_equivalent(tokens: list[str]) -> list[str]:
    r"""Notation-equivalent form for cross-dataset comparison (CROHME): a braced single token
    before a script, {x}^{2} or \int{A}_{m}, is the same formula as x^{2} or \int A_{m}; spaces
    carry no meaning. Applied symmetrically to reference and hypothesis, never to MathWriting's
    own metric."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i:i + 4]
        if (len(t) == 4 and t[0] == "{" and t[2] == "}" and t[3] in ("^", "_") and t[1] not in ("{", "}")
                and (not out or out[-1] not in ("^", "_"))):
            out.append(t[1]); i += 3; continue
        out.append(tokens[i]); i += 1
    return [x for x in out if x.strip()]


def score(pairs: Iterable[tuple[str, str]], canon=None) -> Score:
    """pairs: (reference, hypothesis) LaTeX strings. Order matters for CER's denominator.
    canon: optional token-list transform applied to both sides (e.g. braces_equivalent)."""
    s = Score()
    for ref, hyp in pairs:
        r, h = tokenize(ref), tokenize(hyp)
        if canon:
            r, h = canon(r), canon(h)
        ops = edit_ops(r, h)
        s.n += 1
        s.ref_tokens += len(r)
        s.edits += len(ops)
        s.exact += not ops
        s.within1 += len(ops) <= 1
        s.within2 += len(ops) <= 2
        s.confusions.update((k, a, b) for k, a, b in ops)
    return s
