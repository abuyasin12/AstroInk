"""LaTeX tokenization compatible with the MathWriting evaluation.

The command regex is taken from the MathWriting reference code
(google-research/mathwriting/mathwriting_code_examples.ipynb,
Copyright Google LLC, Apache License 2.0), so that our CER numbers are directly
comparable with the published MathWriting baselines (Gervais et al., 2024,
arXiv:2404.10690, Section 2.2 and Appendix B).

The _COMMAND_RE pattern retains its Apache-2.0 terms; see NOTICE and
LICENSES/Apache-2.0.txt. AsterInk added the standalone tokenizer integration
and whitespace normalization; the remaining code is original AsterInk code.
"""
from __future__ import annotations

import re

_COMMAND_RE = re.compile(r"\\(mathbb{[a-zA-Z]}|begin{[a-z]+}|end{[a-z]+}|operatorname\*|[a-zA-Z]+|.)")


def normalize_spaces(s: str) -> str:
    """Drop spaces except where MathWriting's normalised labels keep them.

    Rule derived from the MathWriting train labels (verified by
    training/scripts/check_space_rule.py): a space survives only between a letter command
    (e.g. \\rightarrow) and a following letter, and directly after a row break (\\\\).
    """
    toks = tokenize(s)
    out = []
    for k, t in enumerate(toks):
        if t == " ":
            prev = toks[k - 1] if k else ""
            nxt = toks[k + 1] if k + 1 < len(toks) else ""
            letter_cmd = len(prev) > 1 and prev[0] == "\\" and prev[1:].isalpha()
            if (letter_cmd and nxt[:1].isalpha()) or prev == "\\\\":
                out.append(" ")
            continue
        out.append(t)
    return "".join(out)


def tokenize(s: str) -> list[str]:
    """Split a LaTeX math string into tokens, e.g. r"\\frac{a}{2}" -> [\\frac, {, a, }, {, 2, }]."""
    tokens: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\":
            m = _COMMAND_RE.match(s, i)
            tok = m.group(0) if m else "\\"
        else:
            tok = s[i]
        tokens.append(tok)
        i += len(tok)
    return tokens
