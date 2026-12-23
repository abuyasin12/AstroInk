import unittest

import numpy as np

from asterink_ml.preprocess import N_FEATURES, letter_height, normalize


def line(x0, y0, x1, y1, n=20, t0=0.0):
    t = np.linspace(0, 1, n)
    return np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, t0 + 100 * t], axis=1)


class PreprocessTest(unittest.TestCase):
    def test_letter_height_ignores_bars_and_dots(self):
        strokes = [line(0, 0, 0, 10), line(5, 0, 5, 10), line(0, 20, 30, 20), np.array([[3, 30, 0.0]])]
        self.assertAlmostEqual(letter_height(strokes), 10.0)

    def test_scale_invariance(self):
        strokes = [line(0, 0, 0, 10), line(5, 0, 8, 10)]
        big = [s * np.array([7.0, 7.0, 1.0]) for s in strokes]
        f1, s1 = normalize(strokes)
        f2, s2 = normalize(big)
        np.testing.assert_allclose(f1, f2, atol=1e-5)
        np.testing.assert_array_equal(s1, s2)

    def test_features_and_source_links(self):
        strokes = [line(0, 0, 0, 10), np.array([[4.0, 5.0, 300.0]])]
        feats, sid = normalize(strokes, step=0.1)
        self.assertEqual(feats.shape[1], N_FEATURES)
        self.assertEqual(sid[-1], 1)  # the dot keeps its own stroke index
        self.assertEqual(feats[0, 4], 1.0)  # stroke start flag
        self.assertEqual(feats[-1, 5], 1.0)  # stroke end flag
        self.assertEqual(int((sid == 0).sum()), 11)  # 1 letter height / 0.1 + 1

    def test_empty(self):
        feats, sid = normalize([])
        self.assertEqual(feats.shape, (0, N_FEATURES))


if __name__ == "__main__":
    unittest.main()
