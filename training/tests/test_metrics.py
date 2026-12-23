# MathWriting reference examples: Copyright Google LLC, Apache-2.0.
# Adapted into AsterInk unit tests; see NOTICE and LICENSES/Apache-2.0.txt.
import unittest

from asterink_ml.inkml import parse_inkml
from asterink_ml.metrics import edit_ops, score
from asterink_ml.tokens import tokenize


class TokenizeTest(unittest.TestCase):
    def test_reference_example(self):
        # Example from the MathWriting reference notebook.
        self.assertEqual(
            tokenize(r"\frac{\alpha}{2}\begin{matrix}1&0\\0&1\end{matrix}\not\in\mathbb{R}"),
            ["\\frac", "{", "\\alpha", "}", "{", "2", "}", "\\begin{matrix}", "1", "&", "0",
             "\\\\", "0", "&", "1", "\\end{matrix}", "\\not", "\\in", "\\mathbb{R}"],
        )

    def test_trailing_backslash(self):
        self.assertEqual(tokenize("a\\"), ["a", "\\"])


class MetricsTest(unittest.TestCase):
    def test_reference_cer(self):
        # MathWriting notebook: 5 mistakes over 19 reference tokens = 26.3 %.
        pairs = [(r"\sqrt{2}", r"\sqrt{2}"), (r"\frac{i}{2}", r"\frac{1}{2}"),
                 ("a^{2}", r"\alpha^{2}"), ("def", "abc")]
        s = score(pairs)
        self.assertEqual((s.edits, s.ref_tokens), (5, 19))
        self.assertAlmostEqual(s.cer, 5 / 19)
        self.assertEqual(s.exact, 1)
        self.assertEqual(s.within1, 3)

    def test_edit_ops(self):
        self.assertEqual(edit_ops(list("ab"), list("acb")), [("ins", None, "c")])
        self.assertEqual(edit_ops(list("ab"), list("b")), [("del", "a", None)])


class InkmlTest(unittest.TestCase):
    def test_parse(self):
        ink = parse_inkml(
            '<ink xmlns="http://www.w3.org/2003/InkML">'
            '<annotation type="normalizedLabel">x^{2}</annotation>'
            '<trace>1 2 0,3 4 10</trace><trace>5 6</trace></ink>'
        )
        self.assertEqual(ink.label, "x^{2}")
        self.assertEqual(len(ink.strokes), 2)
        self.assertEqual(ink.strokes[0].shape, (2, 3))
        self.assertEqual(ink.n_points, 3)


if __name__ == "__main__":
    unittest.main()


class BracesEquivalentTest(unittest.TestCase):
    def test_symmetric_and_narrow(self):
        from asterink_ml.metrics import braces_equivalent, score
        eq = lambda a, b: score([(a, b)], canon=braces_equivalent).exact == 1  # noqa: E731
        self.assertTrue(eq(r"\int{A}_{m}", r"\int A_{m}"))
        self.assertTrue(eq(r"{\pi}^{2}", r"\pi^{2}"))
        self.assertFalse(eq(r"{ab}^{2}", r"ab^{2}"))  # a group of several tokens keeps its meaning
        self.assertFalse(eq(r"x^{2}", r"x^{3}"))
        self.assertTrue(score([(r"\int{A}_{m}", r"\int A_{m}")]).exact == 0)  # strict metric unchanged
