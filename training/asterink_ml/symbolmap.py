"""Map symbol labels of the open sources (HWRT, Detexify, UJI) onto MathWriting tokens.

MathWriting normalisation (arXiv:2404.10690 Section 4) collapses synonyms (\\leq -> \\le),
keeps only \\mathbb as font, and drops variants such as \\varepsilon. Labels that map to
None are not used (fonts like \\mathcal, symbols outside the token set).

COMPOSITES lists tokens that no open source contains as a sample, and how the synthesizer
builds them from real hand-written parts (design decision B14).
"""
from __future__ import annotations

import re

SYNONYMS = {
    "\\leq": "\\le", "\\geq": "\\ge", "\\neq": "\\ne", "\\leqslant": "\\le", "\\geqslant": "\\ge",
    "\\ast": "*", "\\varepsilon": "\\epsilon", "\\varrho": "\\rho", "\\varkappa": "\\kappa",
    "\\mid": "|", "\\vert": "|", "\\setminus": "\\backslash", "\\varnothing": "\\emptyset",
    "\\Longleftrightarrow": "\\iff", "\\Leftrightarrow": "\\Leftrightarrow",
    "\\Longrightarrow": "\\Rightarrow", "\\longrightarrow": "\\longrightarrow",
    "\\to": "\\rightarrow", "\\gets": "\\leftarrow", "\\sqrt{}": "\\sqrt", "\\lbrace": "\\{",
    "\\rbrace": "\\}", "\\textbackslash": "\\backslash", "\\textasciicircum": "^",
    "\\colon": ":", "\\lvert": "|", "\\rvert": "|", "\\vartriangle": "\\triangle",
    "\\textless": "<", "\\textgreater": ">", "\\textbraceleft": "\\{", "\\textbraceright": "\\}",
    "\\textpm": "\\pm", "\\degree": "\\circ", "\\textperiodcentered": "\\cdot", "\\textbar": "|",
    "\\textasteriskcentered": "*", "\\textdiv": "\\div", "\\texttimes": "\\times",
    "\\textminus": "-", "\\textdollar": "\\$",
}
_DS = re.compile(r"\\mathds\{([A-Z])\}")


def to_mw_token(label: str, mw_tokens: set[str]) -> str | None:
    """Return the MathWriting token for a source label, or None if it has no equivalent."""
    label = label.strip()
    label = SYNONYMS.get(label, label)
    m = _DS.fullmatch(label)
    if m:
        label = f"\\mathbb{{{m.group(1)}}}"
    return label if label in mw_tokens else None


# token -> recipe. Parts are tokens with real samples; geometry is applied by synth.py.
COMPOSITES = {
    "=": ("stack", "-", "-"),               # two horizontal bars
    "\\frac": ("bar", "-"),                 # fraction bar: one bar stretched to the box width
    "\\overline": ("bar", "-"),
    "\\underline": ("bar", "-"),
    "\\vec": ("bar", "\\rightarrow"),
    "\\hat": ("accent", "\\wedge"),
    "\\dot": ("accent", "."),
    "\\tilde": ("accent", "\\sim"),
    "\\ne": ("overlay", "=", "/"),
    "\\not": ("accent", "/"),
}
