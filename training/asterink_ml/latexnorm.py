"""Normalise free-form LaTeX (e.g. from web text) to the MathWriting label conventions.

Used to build a text-only corpus for the language model (option 1, report 2026-11-13).
MathWriting labels are normalised: `\\le` not `\\leq`, every script and fraction argument in
braces (`x^{2}`), no `\\left`/`\\right`, no spacing commands, function names as plain
letters (`sin`), matrices as `(\\begin{matrix}...\\end{matrix})`. Anything we cannot map
safely raises `Unsupported`; such formulas are skipped rather than guessed.
"""
from __future__ import annotations

import re

from .tokens import normalize_spaces, tokenize


class Unsupported(ValueError):
    pass


DROP = {"\\left", "\\right", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\big", "\\Big", "\\bigg", "\\Bigg",
        "\\biggl", "\\biggr", "\\Biggl", "\\Biggr", "\\displaystyle", "\\textstyle", "\\scriptstyle", "\\limits",
        "\\nolimits", "\\,", "\\;", "\\:", "\\!", "\\quad", "\\qquad", "~", "\\ ", " ", "\\middle", "\\mathstrut"}
MAP = {"\\leq": ["\\le"], "\\geq": ["\\ge"], "\\neq": ["\\ne"], "\\to": ["\\rightarrow"], "\\gets": ["\\leftarrow"],
       "\\lbrace": ["\\{"], "\\rbrace": ["\\}"], "\\lvert": ["|"], "\\rvert": ["|"], "\\vert": ["|"], "\\mid": ["|"],
       "\\lVert": ["\\|"], "\\rVert": ["\\|"], "\\Vert": ["\\|"], "\\cdots": ["\\cdot"] * 3, "\\ldots": ["."] * 3,
       "\\dots": ["."] * 3, "\\dotsc": ["."] * 3, "\\dotsb": ["\\cdot"] * 3, "\\varepsilon": ["\\epsilon"],
       "\\colon": [":"], "\\lt": ["<"], "\\gt": [">"], "\\land": ["\\wedge"], "\\lor": ["\\vee"], "\\lnot": ["\\neg"],
       "\\ast": ["*"], "\\star": ["*"], "\\leqslant": ["\\le"], "\\geqslant": ["\\ge"], "\\implies": ["\\Rightarrow"],
       "\\Longrightarrow": ["\\Rightarrow"], "\\longmapsto": ["\\mapsto"], "\\owns": ["\\ni"], "\\setminus": ["\\backslash"],
       "\\lbrack": ["["], "\\rbrack": ["]"], "\\infin": ["\\infty"], "'": ["\\prime"], "\\varnothing": ["\\emptyset"],
       "\\bar": ["\\overline"], "\\widehat": ["\\hat"], "\\widetilde": ["\\tilde"], "\\dfrac": ["\\frac"],
       "\\tfrac": ["\\frac"], "\\cfrac": ["\\frac"], "\\iiint": ["\\int", "\\int", "\\int"], "\\neg": ["\\neg"],
       "\\vartriangle": ["\\triangle"], "\\bigtriangleup": ["\\triangle"], "\\coloneqq": [":", "="]}
FUNCS = {"\\sin", "\\cos", "\\tan", "\\cot", "\\sec", "\\csc", "\\log", "\\ln", "\\exp", "\\lim", "\\max", "\\min",
         "\\sup", "\\inf", "\\det", "\\dim", "\\ker", "\\deg", "\\gcd", "\\arg", "\\sinh", "\\cosh", "\\tanh",
         "\\arcsin", "\\arccos", "\\arctan", "\\Pr", "\\hom", "\\lg", "\\mod", "\\bmod", "\\liminf", "\\limsup"}
UNWRAP = {"\\mathrm", "\\text", "\\mathit", "\\mathbf", "\\textbf", "\\textrm", "\\textit", "\\operatorname",
          "\\mathsf", "\\boldsymbol", "\\bm", "\\mathcal", "\\mathscr", "\\mathfrak", "\\mbox", "\\rm", "\\bf", "\\it"}
ONE_ARG = {"\\hat", "\\overline", "\\underline", "\\vec", "\\tilde", "\\dot", "\\sqrt"}
ENV = {"matrix": ("", ""), "pmatrix": ("(", ")"), "bmatrix": ("[", "]"), "vmatrix": ("|", "|"),
       "Bmatrix": ("\\{", "\\}"), "smallmatrix": ("", "")}


class _Parser:
    def __init__(self, toks: list[str]):
        self.t, self.i = toks, 0

    def peek(self):
        while self.i < len(self.t) and self.t[self.i] in DROP:
            if self.t[self.i] in ("\\left", "\\right", "\\middle") and self.i + 1 < len(self.t) and self.t[self.i + 1] == ".":
                self.i += 1  # \left. is an invisible delimiter
            self.i += 1
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        x = self.peek()
        self.i += 1
        return x

    def seq(self, stop: str | None = None) -> list[str]:
        out: list[str] = []
        while True:
            x = self.peek()
            if x is None:
                if stop is not None:
                    raise Unsupported("unclosed group")
                return out
            if x == stop:
                self.i += 1
                return out
            if x == "}" or x.startswith("\\end{"):
                if stop is None:
                    raise Unsupported("unbalanced")
                if x.startswith("\\end{") and stop == x:
                    self.i += 1
                    return out
                raise Unsupported("mismatched")
            out += self.item()

    def arg(self) -> list[str]:
        """One argument: a {group} or a single item; always returned as { ... }."""
        x = self.peek()
        if x is None:
            raise Unsupported("missing argument")
        if x == "{":
            self.i += 1
            return ["{"] + self.seq("}") + ["}"]
        body = self.item()
        return ["{"] + body + ["}"]

    def item(self) -> list[str]:
        x = self.take()
        if x == "{":
            body = self.seq("}")
            # MathWriting keeps a bare group only as the base of a script: {x^{a}}^{b}
            if self.peek() in ("^", "_"):
                return ["{"] + body + ["}"]
            return body
        if x in ("^", "_"):
            return [x] + self.arg()
        if x in MAP:
            x2 = MAP[x]
            if x2 == ["\\frac"]:
                return ["\\frac"] + self.arg() + self.arg()
            if len(x2) == 1 and x2[0] in ONE_ARG:
                return [x2[0]] + self.arg()
            return list(x2)
        if x == "\\frac":
            return ["\\frac"] + self.arg() + self.arg()
        if x == "\\sqrt":
            out = ["\\sqrt"]
            if self.peek() == "[":
                self.i += 1
                inner = []
                while self.peek() not in ("]", None):
                    inner += self.item()
                if self.take() != "]":
                    raise Unsupported("sqrt index")
                out += ["["] + inner + ["]"]
            return out + self.arg()
        if x in ONE_ARG:
            return [x] + self.arg()
        if x in FUNCS:
            return list(x[1:])
        if x in UNWRAP:
            a = self.arg()
            return a[1:-1]
        if x == "\\mathbb":
            a = self.arg()
            if len(a) == 3 and len(a[1]) == 1 and a[1].isalpha():
                return ["\\mathbb{" + a[1] + "}"]
            return ["\\mathbb"] + a  # e.g. \mathbb{1}: MathWriting keeps the command with a group
        if x.startswith("\\begin{"):
            name = x[7:-1]
            if name not in ENV:
                raise Unsupported(f"env {name}")
            lo, hi = ENV[name]
            body = self.seq("\\end{" + name + "}")
            return ([lo] if lo else []) + ["\\begin{matrix}"] + body + ["\\end{matrix}"] + ([hi] if hi else [])
        return [x]


def normalize_latex(s: str, vocab: set[str] | None = None) -> str:
    """Return the MathWriting-style form of `s`, or raise Unsupported."""
    s = re.sub(r"\s+", " ", s).strip().strip("$").strip()
    toks = [t for t in tokenize(s)]
    out = _Parser(toks).seq(None)
    if vocab is not None:
        bad = [t for t in out if t not in vocab]
        if bad:
            raise Unsupported(f"out of vocabulary: {bad[:3]}")
    return normalize_spaces("".join(_join(out)))


def _join(toks: list[str]) -> list[str]:
    out: list[str] = []
    for t in toks:
        if out and len(out[-1]) > 1 and out[-1][0] == "\\" and out[-1][1:].isalpha() and t[:1].isalpha():
            out.append(" ")
        elif out and out[-1] == "\\\\":  # MathWriting keeps a space after a row break
            out.append(" ")
        out.append(t)
    return out
