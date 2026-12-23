"""Arabic text-line recognition from images (nc reference experiment, 2026-11-13).

The Arabic sources at hand (KHATT, OnlineKhatt on Hugging Face) are line images, not pen
strokes, so this is an image model: the app would render the user's ink to a line image. See
docs/plan-text-recognition.md.

Text conventions:
- Training targets drop tashkeel (diacritics) and tatweel and collapse spaces: the line images
  rarely carry diacritics consistently, and the KITAB-Bench metric removes them as well.
- Images are flipped horizontally, so reading order runs left to right in the image. The CTC
  target is then the logical (Unicode) order, except that left-to-right runs inside the line
  (digits, Latin) appear mirrored: `visual_order` reverses exactly those runs, and is its own
  inverse.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import torch
from torch import nn

TASHKEEL = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
LTR_RUN = re.compile(r"[0-9٠-٩۰-۹A-Za-z]+")
HEIGHT = 64
Q = 0.001  # robust_crop: ignore this fraction of ink pixels on each side (chosen on dev, 2026-11-13)


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = TASHKEEL.sub("", s).replace("ـ", "")
    return re.sub(r"\s+", " ", s).strip()


def kitab_normalize(text: str) -> str:
    """The preprocessing of the KITAB-Bench OCR metric (ocr-eval/metrics.py), reimplemented:
    no diacritics, one alef, teh marbuta -> heh, alef maksura -> yeh, no tatweel, single spaces."""
    text = TASHKEEL.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = re.sub(r"(ـ+)|\s+", lambda m: " " if m.group(0).isspace() else "", text)
    return text.strip()


def visual_order(s: str) -> str:
    return LTR_RUN.sub(lambda m: m.group(0)[::-1], s)


def prepare_image(gray: np.ndarray, binarize: bool, robust_crop: bool = False, flip: bool = True) -> np.ndarray | None:
    """uint8 grayscale (ink dark) -> uint8 (HEIGHT, W) with ink = 255, cropped, flipped.

    flip: mirror the image (right-to-left scripts); False for Latin script (RIMES, 2026-11-14).
    robust_crop: crop to the Q and 1-Q quantiles of the ink pixels instead of all ink, so a stray
    mark far from the line does not shrink the text (seen in KITAB-Bench KHATT, 2026-11-13)."""
    g = gray.astype(np.float32)
    if binarize:  # Otsu threshold: scans -> clean ink like rendered pen strokes
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        p = hist / hist.sum()
        omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
        sigma = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
        ink = (g < np.argmax(sigma)).astype(np.float32)
    else:
        ink = np.clip((255.0 - g) / 255.0, 0, 1)
        ink = np.where(ink > 0.15, ink, 0)
    ys, xs = np.nonzero(ink > 0.3)
    if len(xs) < 10:
        return None
    pad = 4
    if robust_crop:
        (ya, yb), (xa, xb) = np.quantile(ys, [Q, 1 - Q]).astype(int), np.quantile(xs, [Q, 1 - Q]).astype(int)
    else:
        ya, yb, xa, xb = ys.min(), ys.max(), xs.min(), xs.max()
    y0, y1 = max(ya - pad, 0), min(yb + pad + 1, ink.shape[0])
    x0, x1 = max(xa - pad, 0), min(xb + pad + 1, ink.shape[1])
    ink = ink[y0:y1, x0:x1]
    from PIL import Image
    h, w = ink.shape
    nw = max(8, min(2400, int(round(w * HEIGHT / h))))
    im = Image.fromarray((ink * 255).astype(np.uint8)).resize((nw, HEIGHT), Image.BILINEAR)
    a = np.asarray(im)
    return np.ascontiguousarray(a[:, ::-1] if flip else a)


class LineRecognizer(nn.Module):
    """CNN (height 64 -> 2, width stride 4) + BiLSTM + CTC."""

    def __init__(self, vocab_size: int, hidden: int = 256, layers: int = 3, dropout: float = 0.2):
        super().__init__()

        def block(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)] + \
                ([nn.MaxPool2d(pool)] if pool else [])
        self.cnn = nn.Sequential(*block(1, 64, (2, 2)), *block(64, 128, (2, 2)), *block(128, 256, None),
                                 *block(256, 256, (2, 1)), *block(256, 256, None), *block(256, 256, (2, 1)),
                                 *block(256, 384, (2, 1)), nn.Dropout2d(0.1))
        self.proj = nn.Linear(384 * 2, hidden * 2)
        self.rnn = nn.LSTM(hidden * 2, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                           dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 64, W) float, ink = 1 -> CTC log-probs (B, W/4, V)."""
        f = self.cnn(x)  # (B, C, 2, W/4)
        b, c, h, w = f.shape
        f = self.proj(f.permute(0, 3, 1, 2).reshape(b, w, c * h))
        f, _ = self.rnn(self.drop(f))
        return self.out(self.drop(f)).log_softmax(-1)


def ctc_greedy(logp: torch.Tensor, lengths: torch.Tensor, itos: list[str], rtl: bool = True) -> list[str]:
    best = logp.argmax(-1).cpu().numpy()
    out = []
    for row, n in zip(best, lengths.tolist()):
        prev, chars = 0, []
        for k in row[:n]:
            if k != prev and k != 0:
                chars.append(itos[k])
            prev = k
        out.append(visual_order("".join(chars)) if rtl else "".join(chars))
    return out
