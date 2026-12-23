"""Generator of school-mathematics expressions (Dutch secondary school and first-year
higher education), as LaTeX in MathWriting-normalised style.

Two notation profiles, matching src/notation/profiles.ts:
  - "nl":       decimal comma (1,5), ';' between coordinates, ':' for division allowed,
                Dutch log notation with the base as a left superscript (^{2}log(8)).
  - "standard": decimal point (1.5), ',' between coordinates.

MathWriting normalisation conventions followed here (see arXiv:2404.10690 Section 4):
function names as plain letters (sin, log, lim), \\rightarrow, \\le/\\ge/\\ne, \\% for
percent, ^{\\prime} for primes, braces around every sub/superscript, no \\left/\\right,
spaces only where a command would otherwise merge with a following letter.

Used for (1) prompts of the hand-written school-math test set (design decision B2) and
(2) later, label corpora for synthetic training data.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

from .tokens import normalize_spaces

PROFILES = ("nl", "standard")
VARS = "xxxxyyatpqnk"
FUNCS = "fghk"


@dataclass(frozen=True)
class Expr:
    latex: str
    category: str
    profile: str


class _G:
    def __init__(self, rng: random.Random, profile: str):
        self.r, self.p = rng, profile

    # numbers -------------------------------------------------------------
    def int_(self, lo=1, hi=12) -> str:
        return str(self.r.randint(lo, hi))

    def sint(self, lo=-12, hi=12) -> str:
        v = 0
        while v == 0:
            v = self.r.randint(lo, hi)
        return str(v)

    def dec(self, hi=20, places=None) -> str:
        places = places or self.r.choice((1, 1, 2))
        s = f"{self.r.uniform(0.1, hi):.{places}f}"
        return s.replace(".", ",") if self.p == "nl" else s

    def num(self) -> str:
        return self.r.choice((self.int_(), self.int_(1, 100), self.dec()))

    def sep(self) -> str:  # coordinate / list separator
        return ";" if self.p == "nl" else ","

    def fmt(self, value: float, places: int = 2) -> str:
        """Format a computed number in the profile's notation (no trailing zeros)."""
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        s = f"{value:.{places}f}".rstrip("0").rstrip(".")
        return s.replace(".", ",") if self.p == "nl" else s

    def times(self) -> str:
        # Trailing space: keeps "\cdot x" apart; normalize_spaces drops it before non-letters.
        return self.r.choice(("\\cdot ", "\\times ")) if self.p == "standard" else self.r.choice(("\\cdot ", "\\cdot ", "\\times "))

    def div(self) -> str:
        return ":" if self.p == "nl" and self.r.random() < 0.6 else "\\div"

    def var(self) -> str:
        return self.r.choice(VARS)

    # building blocks -----------------------------------------------------
    def coef(self, v: str) -> str:
        c = self.r.choice(("", "", "-", self.int_(2, 9), "-" + self.int_(2, 9), self.dec(9)))
        return f"{c}{v}"

    def signed(self, term: str) -> str:
        return term if term.startswith("-") else "+" + term

    def poly(self, v: str, deg: int) -> str:
        terms = []
        for d in range(deg, -1, -1):
            if d < deg and self.r.random() < 0.3:
                continue
            c = self.r.choice(("", self.int_(2, 9), "-" + self.int_(2, 9), "-")) if d else self.sint()
            if d == 0:
                terms.append(c)
            else:
                terms.append(f"{c}{v}" + (f"^{{{d}}}" if d > 1 else ""))
        out = terms[0]
        for t in terms[1:]:
            out += self.signed(t)
        return out

    def frac(self, a: str, b: str) -> str:
        return f"\\frac{{{a}}}{{{b}}}"


def _arith(g: _G) -> str:
    """Arithmetic with correct results (writers should see plausible school maths)."""
    r = g.r
    a, b = r.randint(2, 12), r.randint(2, 12)
    p, q = r.randint(1, 9), r.randint(2, 12)
    s, t = r.randint(1, 9), r.randint(2, 12)
    x, y = round(r.uniform(0.1, 20), r.choice((1, 2))), round(r.uniform(0.1, 20), 1)
    base, exp = r.randint(2, 9), r.randint(2, 4)
    neg = -r.randint(1, 9)
    n = r.randint(2, 200)
    pct, whole = r.choice((5, 10, 15, 20, 25, 30, 40, 50, 75)), r.randint(1, 40) * 10
    num = (p * t + s * q)
    return r.choice((
        f"{g.fmt(x)}+{g.fmt(y)}={g.fmt(x + y)}",
        f"{g.fmt(x)}-{g.fmt(y)}={g.fmt(x - y)}",
        f"{a}{g.times()}{b}={a * b}",
        f"{a * b}{g.div()}{b}={a}",
        f"-{a}-({neg})={-a - neg}",
        f"{g.frac(p, q)}+{g.frac(s, t)}={g.frac(num, q * t)}",
        f"{base}^{{{exp}}}={base ** exp}",
        f"({neg})^{{{exp}}}={neg ** exp}",
        f"\\sqrt{{{n}}}\\approx{g.fmt(n ** 0.5, 2)}",
        f"{pct}\\%{g.times()}{whole}={g.fmt(pct * whole / 100)}",
        f"{g.fmt(round(r.uniform(1, 9.99), 2))}{g.times()}10^{{{r.choice((-1, 1)) * r.randint(1, 9)}}}",
    ))


def _algebra(g: _G) -> str:
    v = g.var()
    a, b = g.int_(2, 9), g.sint()
    return g.r.choice((
        f"{g.coef(v)}{g.signed(g.sint())}={g.coef(v)}{g.signed(g.sint())}",
        (lambda c: f"{a}({v}{g.signed(str(c))})={a}{v}{g.signed(str(int(a) * c))}")(int(g.sint())),
        (lambda p, q: f"({v}{g.signed(str(p))})({v}{g.signed(str(q))})={v}^{{2}}"
         + ("" if p + q == 0 else g.signed(("" if p + q == 1 else "-" if p + q == -1 else str(p + q)) + v))
         + g.signed(str(p * q)))(int(g.sint(-9, 9)), int(g.sint(-9, 9))),
        f"{g.poly(v, 2)}=0",
        f"{v}=\\frac{{-b\\pm\\sqrt{{b^{{2}}-4ac}}}}{{2a}}",
        f"D=b^{{2}}-4ac={g.sint(-50, 99)}",
        f"{g.coef(v)}{g.signed(g.sint())}{g.r.choice(('<', '>', '\\le', '\\ge'))}{g.sint()}",
        f"\\frac{{{g.poly(v, 1)}}}{{{a}}}={g.frac(g.poly(v, 1), g.int_(2, 9))}",
        (lambda m, k: f"{v}^{{{m}}}{g.times()}{v}^{{{k}}}={v}^{{{m + k}}}")(int(a), g.r.randint(2, 9)),
        f"\\sqrt{{{v}}}={v}^{{\\frac{{1}}{{2}}}}",
        f"{v}={g.sint()}\\vee {v}={g.sint()}",
        f"({v}{g.signed(b)})^{{2}}={v}^{{2}}{g.signed(str(2 * int(b)) + v)}+{int(b) ** 2}",
    ))


def _functions(g: _G) -> str:
    f, v = g.r.choice(FUNCS), g.r.choice("xxxt")
    base = g.dec(1.9, 2)  # growth factor, e.g. 0,85 or 1,05
    log = (lambda bse, arg: f"^{{{bse}}}log({arg})") if g.p == "nl" else (lambda bse, arg: f"log_{{{bse}}}({arg})")
    return g.r.choice((
        f"{f}({v})={g.poly(v, g.r.choice((1, 2, 3)))}",
        f"{f}({v})=\\sqrt{{{g.poly(v, 1)}}}",
        f"{f}({v})=\\frac{{{g.int_(1, 20)}}}{{{g.poly(v, 1)}}}{g.signed(g.sint())}",
        f"{f}({v})={g.int_(10, 900)}{g.times()}{base}^{{{v}}}",
        f"{f}({v})={g.int_(2, 9)}{g.times()}2^{{{v}{g.signed(g.sint())}}}",
        f"{f}({v})={log(g.int_(2, 10), v)}",
        (lambda b, e: f"{log(b, b ** e)}={e}")(g.r.randint(2, 5), g.r.randint(2, 4)),
        f"{f}^{{\\prime}}({v})={g.poly(v, g.r.choice((1, 2)))}",
        f"\\frac{{d{f}}}{{d{v}}}={g.poly(v, 1)}",
        f"{f}({v})=e^{{{g.coef(v)}}}",
        f"ln({v})={g.dec(9)}",
        f"{f}({v})={g.r.choice(('', '2', '3', '5', '-'))}sin({g.r.choice(('', '2', '3', '4'))}{v})",
        f"y={g.dec(5)}{v}{g.signed(g.dec(20))}",
    ))


def _trig_geometry(g: _G) -> str:
    A = g.r.choice("ABCPQ")
    s = g.sep()
    return g.r.choice((
        (lambda d: f"sin({d}^{{\\circ}})\\approx{g.fmt(math.sin(math.radians(d)), 3)}")(g.r.randint(1, 89)),
        f"cos(\\alpha)=\\frac{{{g.int_(1, 9)}}}{{{g.int_(10, 20)}}}",
        f"tan(\\alpha)=\\frac{{sin(\\alpha)}}{{cos(\\alpha)}}",
        f"sin^{{2}}(x)+cos^{{2}}(x)=1",
        f"a^{{2}}+b^{{2}}=c^{{2}}",
        f"{A}({g.dec(9)}{s}{g.dec(9)})",
        f"{A}({g.sint()}{s}{g.sint()})",
        f"\\vec{{v}}=(\\begin{{matrix}}{g.sint()}\\\\ {g.sint()}\\end{{matrix}})",
        f"|AB|=\\sqrt{{({g.sint()})^{{2}}+({g.sint()})^{{2}}}}",
        f"\\angle {A}={g.int_(10, 170)}^{{\\circ}}",
        f"O=\\pi r^{{2}}=\\pi{g.times()}{g.int_(2, 9)}^{{2}}",
        f"x=\\frac{{{g.r.choice(('', '2', '3', '5'))}\\pi}}{{{g.r.choice((2, 3, 4, 6))}}}+k{g.times()}2\\pi",
    ))


def _calculus(g: _G) -> str:
    v = g.r.choice("xxt")
    return g.r.choice((
        f"\\int_{{{g.int_(0, 3)}}}^{{{g.int_(4, 9)}}}({g.poly(v, 2)})d{v}",
        (lambda a, b: f"\\int({2 * a}{v}{g.signed(str(b))})d{v}="
         + ("" if a == 1 else "-" if a == -1 else str(a)) + f"{v}^{{2}}"
         + g.signed(("" if b == 1 else "-" if b == -1 else str(b)) + v) + "+C")(
            int(g.sint(-5, 5)), int(g.sint())),
        f"lim_{{{v}\\rightarrow\\infty}}\\frac{{{g.int_(1, 9)}}}{{{v}}}=0",
        (lambda d: f"lim_{{{v}\\rightarrow{d}}}\\frac{{{v}^{{2}}-{d * d}}}{{{v}-{d}}}={2 * d}")(g.r.randint(1, 6)),
        f"F({v})=\\frac{{1}}{{{g.int_(2, 6)}}}{v}^{{{g.int_(2, 6)}}}+C",
        f"\\sum_{{i=1}}^{{n}}i=\\frac{{n(n+1)}}{{2}}",
        f"u_{{n}}={g.int_(1, 9)}{g.times()}{g.int_(2, 5)}^{{n}}",
        f"u_{{n+1}}=u_{{n}}{g.signed(g.sint())}",
        f"P(X{g.r.choice(('\\le', '<', '=', '\\ge'))}{g.int_(0, 9)})={g.dec(1, 3)}",
        f"\\mu={g.dec(100)},\\sigma={g.dec(20)}" if g.p == "standard" else f"\\mu={g.dec(100)};\\sigma={g.dec(20)}",
    ))


CATEGORIES: dict[str, Callable[[_G], str]] = {
    "rekenen": _arith,
    "algebra": _algebra,
    "functies": _functions,
    "meetkunde_goniometrie": _trig_geometry,
    "analyse_kans": _calculus,
}


def generate(n: int, seed: int = 0, profiles: tuple[str, ...] = PROFILES) -> list[Expr]:
    """n distinct expressions, round-robin over categories and profiles (deterministic)."""
    rng = random.Random(seed)
    out, seen = [], set()
    cats = list(CATEGORIES)
    k = 0
    while len(out) < n:
        cat = cats[k % len(cats)]
        prof = profiles[(k // len(cats)) % len(profiles)]
        k += 1
        latex = normalize_spaces(CATEGORIES[cat](_G(rng, prof)))
        if latex in seen:
            continue
        seen.add(latex)
        out.append(Expr(latex, cat, prof))
    return out
