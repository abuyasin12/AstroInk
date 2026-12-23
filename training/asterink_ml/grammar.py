"""Structural LaTeX constraints for decoding (a lesson from MyScript's grammar-driven parser).

MyScript's recognizer only produces candidates that a grammar of spatial relations accepts
(CROHME 2019 system description, Mahdavi et al., ICDAR 2019). Our decoder is free-form and
can emit structure that no label ever has: an unclosed group, `x^` without an argument,
`\\frac{a}` with one argument. Part of our errors are exactly that kind (report 2026-11-13).

This module learns the *syntactic* rules from the training labels instead of writing them by
hand, so they follow MathWriting's normalisation:
  - commands that are always followed by a brace group, and how many groups they take
    (e.g. `^` -> 1, `\\frac` -> 2, `\\sqrt` -> 1 with an optional `[...]` first);
  - brace balance; `}` never closes more than was opened;
  - `\\begin{env}` / `\\end{env}` nesting;
  - the end of the formula only when everything is closed.
`allowed(state)` gives the tokens that keep the prefix inside these rules; decoding masks
the others. The rules are deliberately syntactic only: they never forbid a symbol, so they
cannot make a correct answer impossible as long as the reference itself is well formed
(checked on all train labels by `check()` below).
"""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .tokens import tokenize


@dataclass
class Rules:
    args: dict[str, int]  # command -> number of mandatory brace groups that follow it
    optional: set[str]  # commands that may take [..] before their mandatory group(s)

    def to_json(self) -> str:
        return json.dumps({"args": self.args, "optional": sorted(self.optional)}, indent=1)

    @classmethod
    def from_json(cls, s: str) -> "Rules":
        d = json.loads(s)
        return cls(d["args"], set(d["optional"]))


def _groups_after(t: list[str], i: int) -> tuple[int, bool]:
    """Number of consecutive brace groups right after position i, and whether a [..] came first."""
    j, n, opt = i + 1, 0, False
    if j < len(t) and t[j] == "[":
        depth = 0
        while j < len(t):
            depth += t[j] == "["
            depth -= t[j] == "]"
            j += 1
            if depth == 0:
                break
        opt = True
    while j < len(t) and t[j] == "{":
        depth = 0
        while j < len(t):
            depth += t[j] == "{"
            depth -= t[j] == "}"
            j += 1
            if depth == 0:
                break
        n += 1
    return n, opt


def learn_rules(labels: Iterable[str], min_count: int = 20) -> Rules:
    """A token gets `k` mandatory groups if it is *always* followed by at least k groups."""
    least: dict[str, int] = {}
    count: collections.Counter = collections.Counter()
    opt: set[str] = set()
    for lab in labels:
        t = tokenize(lab)
        for i, x in enumerate(t):
            if x in ("{", "}") or not (x in ("^", "_") or x.startswith("\\")):
                continue
            n, o = _groups_after(t, i)
            count[x] += 1
            least[x] = min(least.get(x, n), n)
            if o:
                opt.add(x)
    args = {x: n for x, n in least.items() if n > 0 and count[x] >= min_count}
    return Rules(args, {x for x in opt if x in args})


@dataclass
class State:
    """Incremental parse state of a token prefix."""
    stack: list = field(default_factory=list)  # frames: ["group"], ["opt"], ["env", name]
    need: list = field(default_factory=list)  # pending mandatory groups per open command (stack of ints)
    expect_open: bool = False  # next token must open a mandatory group
    opt_allowed: bool = False  # next token may be '[' (optional argument)
    ok: bool = True

    def copy(self) -> "State":
        return State([list(f) for f in self.stack], list(self.need), self.expect_open, self.opt_allowed, self.ok)


class Grammar:
    def __init__(self, rules: Rules, vocab_tokens: list[str]):
        self.r = rules
        self.itos = vocab_tokens
        self.open_id = vocab_tokens.index("{")
        self.close_id = vocab_tokens.index("}")
        self.lsq = vocab_tokens.index("[") if "[" in vocab_tokens else -1
        self.rsq = vocab_tokens.index("]") if "]" in vocab_tokens else -1
        self.begin = {i: t[7:-1] for i, t in enumerate(vocab_tokens) if t.startswith("\\begin{")}
        self.end = {i: t[5:-1] for i, t in enumerate(vocab_tokens) if t.startswith("\\end{")}

    def step(self, s: State, tok: int) -> State:
        """State after appending `tok` (s is not modified). ok=False if tok breaks the rules."""
        s = s.copy()
        x = self.itos[tok]
        if s.expect_open:
            if tok == self.open_id:
                s.expect_open, s.opt_allowed = False, False
                s.stack.append(["arg"])
                return s
            if s.opt_allowed and tok == self.lsq:
                s.opt_allowed, s.expect_open = False, False
                s.stack.append(["opt"])
                return s
            s.ok = False
            return s
        if tok == self.open_id:
            s.stack.append(["group"])
        elif tok == self.close_id:
            if not s.stack or s.stack[-1][0] not in ("group", "arg"):
                s.ok = False
                return s
            kind = s.stack.pop()[0]
            if kind == "arg":
                s.need[-1] -= 1
                if s.need[-1] > 0:
                    s.expect_open = True
                else:
                    s.need.pop()
        elif tok == self.rsq and s.stack and s.stack[-1][0] == "opt":
            s.stack.pop()
            s.expect_open = True  # the mandatory group follows the optional one
        elif tok in self.begin:
            s.stack.append(["env", self.begin[tok]])
        elif tok in self.end:
            if not s.stack or s.stack[-1] != ["env", self.end[tok]]:
                s.ok = False
                return s
            s.stack.pop()
        if x in self.r.args:
            s.need.append(self.r.args[x])
            s.expect_open = True
            s.opt_allowed = x in self.r.optional
        return s

    def can_end(self, s: State) -> bool:
        return s.ok and not s.stack and not s.expect_open and not s.need

    def check(self, tokens: list[str]) -> bool:
        ids = {t: i for i, t in enumerate(self.itos)}
        s = State()
        for t in tokens:
            if t not in ids:
                return True  # unknown token: not our business here
            s = self.step(s, ids[t])
            if not s.ok:
                return False
        return self.can_end(s)


def load_grammar(rules_path: str | Path, vocab_tokens: list[str]) -> Grammar:
    return Grammar(Rules.from_json(Path(rules_path).read_text(encoding="utf-8")), vocab_tokens)
