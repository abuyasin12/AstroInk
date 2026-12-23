"""Synthetic previews must preserve both pen strokes and isolated dots."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

from scripts.build_open_synthetic import preview


@unittest.skipIf(Image is None, "Pillow not installed")
class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.strokes = [np.array([[10., 20., 0.], [20., 20., 100.], [20., 30., 200.]]),
                        np.array([[30., 40., 300.]])]

    def test_png_contains_polyline_and_isolated_dot_with_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preview.png"
            label = "[nl] α = 1,5"
            preview(self.strokes, label, path)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                pixels = np.asarray(image.convert("L"))
            self.assertEqual(path.with_suffix(".txt").read_text(encoding="utf-8"), label)
            self.assertLess(pixels.min(), 32)
            self.assertTrue(np.all(pixels[[0, -1], :] == 255))
            self.assertTrue(np.all(pixels[:, [0, -1]] == 255))
            # The polyline and the lower dot occupy two separated bands of rows.
            rows = np.flatnonzero(np.any(pixels < 128, axis=1))
            self.assertEqual(1 + np.count_nonzero(np.diff(rows) > 1), 2)

    def test_translation_and_timing_do_not_change_rendered_ink(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first.png", Path(tmp) / "second.png"
            preview(self.strokes, "x", first)
            shifted = [s + np.array([1000., -100., 5000.]) for s in self.strokes]
            preview(shifted, "x", second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
