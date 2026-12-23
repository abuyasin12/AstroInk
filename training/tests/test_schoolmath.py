import re
import unittest

from asterink_ml.schoolmath import generate
from asterink_ml.tokens import normalize_spaces, tokenize


class SchoolMathTest(unittest.TestCase):
    def setUp(self):
        self.exprs = generate(600, seed=7)

    def test_deterministic_and_distinct(self):
        self.assertEqual([e.latex for e in generate(50, 7)], [e.latex for e in self.exprs[:50]])
        self.assertEqual(len({e.latex for e in self.exprs}), len(self.exprs))

    def test_spacing_and_no_merged_commands(self):
        for e in self.exprs:
            self.assertEqual(normalize_spaces(e.latex), e.latex)
            for t in tokenize(e.latex):
                self.assertNotRegex(t, r"^\\(cdot|times|vee|pi|alpha|angle)[a-z]", e.latex)

    def test_profiles(self):
        # In "standard" a comma may separate numbers, so only "nl" can be checked strictly.
        for e in self.exprs:
            if e.profile == "nl":
                self.assertIsNone(re.search(r"\d\.\d", e.latex), e.latex)

    def test_arithmetic_is_correct(self):
        for e in self.exprs:
            m = re.fullmatch(r"(\d+)\\(?:cdot|times) ?(\d+)=(\d+)", e.latex)
            if m:
                self.assertEqual(int(m[1]) * int(m[2]), int(m[3]), e.latex)


if __name__ == "__main__":
    unittest.main()
