"""Pen strokes with a known character for every point, from open fonts, to measure "aanwijzen".

Joined-up writing (Arabic, cursive Latin) has no public pen data with the character of every
stroke piece. Here a word is shaped with HarfBuzz (correct joining forms and ligatures), every
glyph is filled into a label image (which character owns each pixel), the whole word is thinned to
a one-pixel pen line, and the line is traced into strokes: a connected piece is one stroke
(branches become extra strokes, as a pen lift), dots and marks are separate strokes written after
the body they belong to. Every point keeps the index of its character. A small random slant,
scale and wobble make each sample differ. It is font ink, not handwriting: the numbers say how
well the stroke assignment works on joined-up shapes, not how well the models read handwriting.

Fonts (SIL Open Font License, data/raw/fonts, from github.com/google/fonts):
  Aref Ruqaa (Arabic, ruqʿah: the everyday handwriting style), Amiri (Arabic, naskh),
  Dancing Script (Latin, joined-up).
Output: runs/alignment/<name>.jsonl (not committed). Usage (repository root):
  python -I training/scripts/make_font_ink_cases.py [--n 300] [--seed 11]
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
FONTS = ROOT / "data/raw/fonts"

ARABIC_WORDS = """
كتاب مدرسة قلم بيت باب ولد بنت معلم طالب درس صف لوح ورقة كرسي طاولة شمس قمر نجمة سماء ماء
نار هواء أرض بحر نهر جبل شجرة زهرة وردة حديقة شارع مدينة قرية سوق مسجد مكتبة سيارة قطار طائرة
سفينة صديق أخ أخت أب أم جد جدة عائلة يوم ليلة صباح مساء أسبوع شهر سنة ساعة دقيقة وقت عمل لعب
أكل شرب نوم قراءة كتابة حساب علم فن لغة كلمة جملة سؤال جواب حرف رقم عدد قلب يد رأس عين أذن
فم وجه شعر قدم رجل امرأة طفل ناس كبير صغير طويل قصير جميل جديد قديم سعيد حزين سريع بطيء أبيض
أسود أحمر أخضر أزرق أصفر حار بارد غني فقير قوي ضعيف كثير قليل أول آخر هنا هناك الآن غدا أمس
مع في على من إلى عن حتى لكن ثم نعم شكرا مرحبا سلام خبز حليب تفاح موز برتقال ماء شاي قهوة سكر
ملح لحم سمك دجاج بيضة أرز طعام غداء عشاء فطور مطبخ غرفة نافذة حائط سقف سرير مفتاح هاتف حاسوب
""".split()

LATIN_WORDS = ("the and that with have this from they will would there their what about which when make like time just know "
               "take people into year good some could them other than then look only come over think also back after work first well way "
               "even want because these give most school teacher water house mother father table window garden letter number world "
               "huis kind boek fiets appel brood juf meester tafel straat vogel zomer winter vriend morgen avond tekst "
               "schrijven lezen rekenen woord bord krijt pen potlood").split()


class PolyPen(BasePen):
    """Glyph outline -> closed polygons (curves flattened)."""

    def __init__(self, glyphset, steps=12):
        super().__init__(glyphset)
        self.polys, self.cur, self.steps = [], [], steps

    def _moveTo(self, p):
        self.cur = [p]

    def _lineTo(self, p):
        self.cur.append(p)

    def _curveToOne(self, p1, p2, p3):
        p0 = self.cur[-1]
        for i in range(1, self.steps + 1):
            t = i / self.steps
            a, b, c, d = (1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3
            self.cur.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur[-1]
        for i in range(1, self.steps + 1):
            t = i / self.steps
            self.cur.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))

    def _closePath(self):
        if len(self.cur) > 2:
            self.polys.append(self.cur)
        self.cur = []

    _endPath = _closePath


def thin(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a boolean image."""
    im = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = im[:-2, 1:-1], im[:-2, 2:], im[1:-1, 2:]
            p5, p6, p7 = im[2:, 2:], im[2:, 1:-1], im[2:, :-2]
            p8, p9 = im[1:-1, :-2], im[:-2, :-2]
            nb = [p2, p3, p4, p5, p6, p7, p8, p9]
            B = sum(x.astype(int) for x in nb)
            seq = nb + [p2]
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(int) for i in range(8))
            c = im[1:-1, 1:-1] == 1
            m = c & (B >= 2) & (B <= 6) & (A == 1)
            m &= ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0) if step == 0 else ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if m.any():
                im[1:-1, 1:-1][m] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1].astype(bool)


NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace(skel: np.ndarray, rtl: bool) -> list[list[tuple[int, int]]]:
    """Skeleton -> strokes (lists of (y, x)). Repeatedly: start at the free end point that comes
    first in the reading direction and walk while there is an undrawn neighbour; a stroke that
    starts next to drawn ink begins at that ink, so branches stay attached (a new pen stroke)."""
    cs = set(zip(*np.nonzero(skel)))
    used: set = set()
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy, dx in NB8 if (p[0] + dy, p[1] + dx) in cs]  # noqa: E731
    first = (lambda p: -p[1]) if rtl else (lambda p: p[1])
    strokes = []
    while len(used) < len(cs):
        free = [p for p in cs if p not in used]
        ends = [p for p in free if sum(q not in used for q in nb(p)) <= 1]
        cur = min(ends or free, key=first)
        attach = [q for q in nb(cur) if q in used]
        path = [attach[0]] if attach else []
        while cur is not None:
            path.append(cur); used.add(cur)
            nxt = [q for q in nb(cur) if q not in used]
            nxt.sort(key=lambda v: (abs(v[0] - cur[0]) + abs(v[1] - cur[1]), first(v)))
            cur = nxt[0] if nxt else None
        if len(path) >= 2:
            strokes.append(path)
    return strokes


def make(word: str, font: Path, rtl: bool, rng: random.Random, em=120):
    blob = hb.Blob.from_file_path(str(font))
    face = hb.Face(blob); hfont = hb.Font(face)
    buf = hb.Buffer(); buf.add_str(word); buf.guess_segment_properties()
    hb.shape(hfont, buf, {})
    tt = TTFont(str(font)); gs = tt.getGlyphSet(); order = tt.getGlyphOrder()
    upem = tt["head"].unitsPerEm; sc = em / upem
    slant = rng.uniform(-0.15, 0.25); sx = rng.uniform(0.9, 1.1)
    chars = list(word)
    # cluster (index in the UTF-8? no: uharfbuzz add_str uses code point indices) -> chars
    clusters = sorted({g.cluster for g in buf.glyph_infos})
    owner_of_cluster = {}
    for i, c in enumerate(clusters):
        nxt = clusters[i + 1] if i + 1 < len(clusters) else len(chars)
        owner_of_cluster[c] = list(range(c, nxt))
    x = 0.0
    glyphs = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        pen = PolyPen(gs); gs[order[info.codepoint]].draw(pen)
        ox, oy = x + pos.x_offset, pos.y_offset
        polys = [[((ox + px) * sc, -(oy + py) * sc) for px, py in poly] for poly in pen.polys]
        glyphs.append((polys, owner_of_cluster[info.cluster][0]))
        x += pos.x_advance
    allp = [p for polys, _ in glyphs for poly in polys for p in poly]
    if not allp:
        return None
    x0 = min(p[0] for p in allp) - 10; y0 = min(p[1] for p in allp) - 10
    W = int(max(p[0] for p in allp) - x0 + 20); H = int(max(p[1] for p in allp) - y0 + 20)
    tf = lambda p: ((p[0] - x0) * sx - (p[1] - y0) * slant + H * 0.3, p[1] - y0)  # noqa: E731
    W2 = int(W * sx + H * 0.6)
    lab = Image.new("I", (W2, H), -1); ink = Image.new("1", (W2, H), 0)
    dl, di = ImageDraw.Draw(lab), ImageDraw.Draw(ink)
    for polys, k in glyphs:
        # even-odd fill per glyph (holes stay open)
        g = Image.new("1", (W2, H), 0); dg = ImageDraw.Draw(g)
        for poly in polys:
            m = Image.new("1", (W2, H), 0); ImageDraw.Draw(m).polygon([tf(p) for p in poly], fill=1)
            g = Image.fromarray(np.logical_xor(np.array(g), np.array(m)))
        ga = np.array(g)
        la = np.array(lab); la[ga] = k; lab = Image.fromarray(la)
        ink = Image.fromarray(np.array(ink) | ga)
    inka, laba = np.array(ink).astype(bool), np.array(lab)
    if not inka.any():
        return None
    skel = thin(inka)
    paths = trace(skel, rtl)
    # body strokes first (in reading order), small marks (dots) right after the body they sit over
    size = [len(p) for p in paths]
    big = max(size)
    body = [p for p in paths if len(p) >= 0.12 * big]
    marks = [p for p in paths if len(p) < 0.12 * big]
    key = (lambda p: -max(q[1] for q in p)) if rtl else (lambda p: min(q[1] for q in p))
    body.sort(key=key)
    ordered = []
    for b in body:
        ordered.append(b)
        bx0, bx1 = min(q[1] for q in b), max(q[1] for q in b)
        for m in [m for m in marks if bx0 - 5 <= sum(q[1] for q in m) / len(m) <= bx1 + 5]:
            ordered.append(m); marks.remove(m)
    ordered += marks
    strokes, point_char, t = [], [], 0
    wob = rng.uniform(0, 0.6)
    for path in ordered:
        pts, labs = [], []
        for i, (y, xx) in enumerate(path):
            if i % 2 and i != len(path) - 1:
                continue
            k = int(laba[y, xx])
            if k < 0:  # thinning can leave a pixel just outside every glyph: nearest owner
                ys, xs = np.nonzero(laba >= 0)
                j = int(np.argmin((ys - y) ** 2 + (xs - xx) ** 2)); k = int(laba[ys[j], xs[j]])
            pts.append({"x": round(xx + rng.uniform(-wob, wob), 1), "y": round(y + rng.uniform(-wob, wob), 1), "t": t}); t += 10
            labs.append(k)
        t += 150
        strokes.append({"id": f"s{len(strokes)}", "points": pts}); point_char.append(labs)
    return {"text": word, "strokes": strokes, "pointChar": point_char}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    out = ROOT / "runs/alignment"; out.mkdir(parents=True, exist_ok=True)
    sets = [("arabic_ruqaa", "ArefRuqaa-Regular.ttf", ARABIC_WORDS, True),
            ("arabic_naskh", "Amiri-Regular.ttf", ARABIC_WORDS, True),
            ("latin_cursive", "DancingScript.ttf", LATIN_WORDS, False)]
    for name, font, words, rtl in sets:
        rng = random.Random(a.seed); n = 0
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            while n < a.n:
                c = make(rng.choice(words), FONTS / font, rtl, rng)
                if c:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n"); n += 1
        print(name, n)


if __name__ == "__main__":
    main()
