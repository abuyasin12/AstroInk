"""Augmentation by decomposing and recombining real formulas (option 5, report 2026-11-13).

Idea from USTC-iFLYTEK's CROHME 2019 system (pattern generation, arXiv:1901.06763): cut
real handwritten formulas into sub-expressions and recombine them into new formulas, so the
recognizer sees more structures written by real hands. CROHME has stroke-level labels;
MathWriting does not, so we take the token -> stroke link from our own model's CTC head and
only use formulas where the greedy CTC output equals the label exactly.

Cut points: top-level relations and commas (outside every group, bracket and environment).
A cut is accepted only when the ink agrees: the strokes before the relation lie entirely to
the left of the strokes after it. From the parts we write
  - the parts themselves (e.g. both sides of an equation);
  - recombinations: left side of formula A + relation of A + right side of formula B, with
    B's ink shifted to follow A's relation.

Usage (from repository root; GPU recommended):
    python training/scripts/build_decomposed.py --ckpt runs/pod/nc-v2/best.pt \\
        --split mathwriting/train --out data/cache/mathwriting/decomposed [--limit N]
The output is derived from MathWriting (CC BY-NC-SA): nc track only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import CachedSplit, write_shard  # noqa: E402
from asterink_ml.data import InkDataset, bucket_batches, collate  # noqa: E402
from asterink_ml.model import InkRecognizer, ModelConfig  # noqa: E402
from asterink_ml.tokens import tokenize  # noqa: E402
from asterink_ml.vocab import Vocab  # noqa: E402

RELATIONS = {"=", "<", ">", "\\le", "\\ge", "\\leq", "\\geq", "\\neq", "\\approx", "\\equiv", "\\sim",
             "\\simeq", "\\cong", "\\rightarrow", "\\Rightarrow", "\\to", "\\Leftrightarrow", "\\in", ","}
# plausible stroke counts per relation symbol (handwritten)
REL_STROKES = {"=": (2,), ",": (1,), "<": (1,), ">": (1,), r"\le": (2, 1), r"\ge": (2, 1), r"\leq": (2, 1),
               r"\geq": (2, 1), r"\neq": (3, 2), r"\approx": (2,), r"\equiv": (3,), r"\sim": (1,),
               r"\simeq": (2,), r"\cong": (2, 3), r"\rightarrow": (1, 2), r"\Rightarrow": (2, 3), r"\to": (1, 2),
               r"\Leftrightarrow": (2, 3, 4), r"\in": (1, 2)}
OPEN = {"{": "}", "(": ")", "[": "]", "\\{": "\\}", "\\langle": "\\rangle"}


def join(tokens: list[str]) -> str:
    """Concatenate tokens, keeping MathWriting's space rule (space between a letter command and a letter)."""
    out = []
    for t in tokens:
        if out and len(out[-1]) > 1 and out[-1][0] == "\\" and out[-1][1:].isalpha() and t[:1].isalpha():
            out.append(" ")
        out.append(t)
    return "".join(out)


def top_level_cuts(tokens: list[str]) -> list[int]:
    depth, cuts = 0, []
    for i, t in enumerate(tokens):
        if t in OPEN or t.startswith("\\begin") or t == "\\left":
            depth += 1
        elif t in OPEN.values() or t.startswith("\\end") or t == "\\right":
            depth -= 1
        elif depth == 0 and t in RELATIONS and 0 < i < len(tokens) - 1:
            cuts.append(i)
        if depth < 0:
            return []
    return cuts


def strip_spaces(toks: list[str]) -> list[str]:
    while toks and toks[0] == " ":
        toks = toks[1:]
    while toks and toks[-1] == " ":
        toks = toks[:-1]
    return toks


def split_strokes(feats: np.ndarray, stroke: np.ndarray, hint: int, counts=(2, 1, 3)):
    """Masks (left, relation, right) over points, or None.

    Tries relation symbols of 1-3 consecutive strokes starting within 3 strokes of the CTC
    hint. Accepted only if the ink is separated horizontally (left < relation < right, with
    0.05 letter heights tolerance) and the relation is at most 2 letter heights wide.
    """
    n = int(stroke.max()) + 1
    x = feats[:, 0]
    lo = np.full(n, np.inf); hi = np.full(n, -np.inf)
    np.minimum.at(lo, stroke, x); np.maximum.at(hi, stroke, x)
    for b1 in sorted(range(max(1, hint - 3), min(n - 1, hint + 2)), key=lambda b: abs(b - hint)):
        for k in counts:
            b2 = b1 + k
            if b2 >= n:
                continue
            if hi[:b1].max() > lo[b1:b2].min() + 0.05 or hi[b1:b2].max() > lo[b2:].min() + 0.05:
                continue
            if hi[b1:b2].max() - lo[b1:b2].min() > 2.0:
                continue
            return stroke < b1, (stroke >= b1) & (stroke < b2), stroke >= b2
    return None


def renorm(feats: np.ndarray, x_shift: float = 0.0) -> np.ndarray:
    f = feats.copy()
    f[:, 0] = f[:, 0] - f[:, 0].min() + x_shift
    f[:, 2:4] = np.diff(f[:, :2], axis=0, prepend=f[:1, :2])
    f[0, 6] = 0.0
    return f


@torch.no_grad()
def ctc_links(model, ds, device, batch_points=60000):
    """For every sample whose greedy CTC output equals the label: stroke index of each token."""
    model.eval()
    lens = ds.lengths()
    batches = bucket_batches(lens, batch_points, False, random.Random(0))
    links = {}
    for n, b in enumerate(batches):
        items = [ds.get(k) for k in b]
        bt = collate(items, ds.vocab.pad)
        mem, _, enc_len, stroke_sub = model.encoder(bt["x"].to(device), bt["lengths"].to(device),
                                                    bt["stroke"].to(device))
        best = model.ctc_head(mem).argmax(-1).cpu()
        stroke_sub = stroke_sub.cpu()
        for j, k in enumerate(b):
            seq, st, prev = [], [], -1
            for t in range(int(enc_len[j])):
                c = int(best[j, t])
                if c != prev and c != 0:
                    seq.append(c); st.append(int(stroke_sub[j, t]))
                prev = c
            if seq == items[j][2]:
                links[k] = st
        if n % 200 == 0:
            print({"batch": n, "of": len(batches), "linked": len(links)}, flush=True)
    return links


@torch.no_grad()
def verify(model, vocab, items, device, batch=128):
    """True where greedy CTC on the part's ink gives exactly the part's tokens."""
    res = []
    for n in range(0, len(items), batch):
        chunk = items[n:n + batch]
        col = [(renorm(f), (s - s.min()).astype(np.int64), [vocab.stoi.get(t, vocab.unk) for t in tk], "", "")
               for f, s, tk in chunk]
        bt = collate(col, vocab.pad)
        mem, _, enc_len, _ = model.encoder(bt["x"].to(device), bt["lengths"].to(device), bt["stroke"].to(device))
        best = model.ctc_head(mem).argmax(-1).cpu()
        for j, c in enumerate(col):
            seq, prev = [], -1
            for t in range(int(enc_len[j])):
                k = int(best[j, t])
                if k != prev and k != 0:
                    seq.append(k)
                prev = k
            res.append(seq == c[2])
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="mathwriting/train")
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--recombine", type=int, default=200000, help="number of recombined formulas")
    ap.add_argument("--min-tokens", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    st = torch.load(a.ckpt, map_location=a.device)
    model = InkRecognizer(ModelConfig(**st["config"])).to(a.device)
    model.load_state_dict(st["model"])
    vocab = Vocab.load(Path(a.ckpt).parent / "vocab.json")
    split = CachedSplit(Path(a.cache) / a.split)
    idx = list(range(len(split)))[: a.limit or None]
    ds = InkDataset(split, vocab, idx, max_points=a.max_points, max_tokens=10000)
    links = ctc_links(model, ds, torch.device(a.device))

    parts = []  # (id, left feats, left strokes, left tokens, rel token, rel feats/strokes, right ...)
    singles = []
    for k, tok_strokes in links.items():
        s = split[ds.indices[k]]
        toks = tokenize(s.label)
        if len(toks) != len(tok_strokes):  # tokenizer vs vocab mismatch (unknown tokens)
            continue
        for c in top_level_cuts(toks):
            # CTC fires at some frame of a symbol, sometimes in the next stroke: search the
            # stroke boundaries near that hint and let the ink decide.
            found = split_strokes(s.feats, s.stroke, tok_strokes[c], REL_STROKES[toks[c]])
            if found is None:
                continue
            left, rel, right = found
            ltok, rtok = strip_spaces(toks[:c]), strip_spaces(toks[c + 1:])
            entry = {"id": s.id, "cut": c, "rel": toks[c], "ltok": ltok, "rtok": rtok,
                     "lf": s.feats[left], "ls": s.stroke[left], "rf": s.feats[right], "rs": s.stroke[right],
                     "xf": s.feats[rel], "xs": s.stroke[rel]}
            parts.append(entry)
            for side, f, sk, tk in (("l", entry["lf"], entry["ls"], ltok), ("r", entry["rf"], entry["rs"], rtok)):
                if len(tk) >= a.min_tokens:
                    singles.append(({"id": f"dec-{s.id}-{c}{side}", "label": join(tk), "source": s.id},
                                    renorm(f), (sk - sk.min()).astype(np.int16)))
            break  # one cut per formula keeps the parts independent
    print({"linked": len(links), "cuts": len(parts), "singles_before_check": len(singles)}, flush=True)
    # Check every cut with the model itself: both parts must be read back exactly (greedy CTC).
    ok = verify(model, vocab, [(e["lf"], e["ls"], e["ltok"]) for e in parts] +
                [(e["rf"], e["rs"], e["rtok"]) for e in parts], torch.device(a.device))
    good = [e for i, e in enumerate(parts) if ok[i] and ok[len(parts) + i]]
    keep_ids = {f"dec-{e['id']}-{e['cut']}" for e in good}
    singles = [x for x in singles if x[0]["id"][:-1] in keep_ids]
    parts = good
    print({"verified_cuts": len(parts), "singles": len(singles)}, flush=True)

    rng = random.Random(a.seed)
    recomb = []
    seen = set()
    rel_parts = [p for p in parts if p["rel"] != ","]
    for _ in range(a.recombine * 3):
        if len(recomb) >= a.recombine or len(rel_parts) < 2:
            break
        pa, pb = rng.sample(rel_parts, 2)
        label = join(pa["ltok"] + [pa["rel"]] + pb["rtok"])
        if label in seen:
            continue
        seen.add(label)
        lf = renorm(pa["lf"])
        xf = pa["xf"].copy(); xf[:, 0] += lf[:, 0].max() - pa["lf"][:, 0].max()
        gap = float(pb["rf"][:, 0].min() - pb["xf"][:, 0].max()) if len(pb["xf"]) else 0.5
        rf = renorm(pb["rf"], x_shift=float(xf[:, 0].max()) + max(0.3, min(gap, 1.5)))
        feats = np.concatenate([lf, xf, rf])
        if len(feats) > a.max_points:
            continue
        feats[:, 2:4] = np.diff(feats[:, :2], axis=0, prepend=feats[:1, :2])
        n_l, n_x = int(pa["ls"].max() - pa["ls"].min() + 1), int(pa["xs"].max() - pa["xs"].min() + 1)
        strokes = np.concatenate([pa["ls"] - pa["ls"].min(), pa["xs"] - pa["xs"].min() + n_l,
                                  pb["rs"] - pb["rs"].min() + n_l + n_x]).astype(np.int16)
        recomb.append(({"id": f"rec-{pa['id']}-{pb['id']}", "label": label, "source": [pa["id"], pb["id"]]},
                       feats.astype(np.float32), strokes))
    items = singles + recomb
    rng.shuffle(items)
    out = Path(a.out)
    for n in range(0, len(items), 20000):
        write_shard(out, n // 20000, items[n:n + 20000])
    (out / "info.json").write_text(json.dumps({
        "source": a.split, "ckpt": a.ckpt, "linked": len(links), "of": len(ds), "cuts": len(parts),
        "singles": len(singles), "recombined": len(recomb), "track": "nc",
        "license": "derived from MathWriting-2024 (CC BY-NC-SA 4.0)"}, indent=1), encoding="utf-8")
    print({"written": len(items), "singles": len(singles), "recombined": len(recomb)}, flush=True)


if __name__ == "__main__":
    main()
