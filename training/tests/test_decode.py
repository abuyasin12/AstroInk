import itertools
import math
import unittest

try:
    import torch
except ImportError:
    torch = None


def collapse(path, blank=0):
    out, prev = [], None
    for p in path:
        if p != prev and p != blank:
            out.append(p)
        prev = p
    return out


@unittest.skipIf(torch is None, "torch not installed")
class CtcPrefixTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.T, self.V = 5, 3  # tokens: 0 = blank, 1, 2
        self.lp = torch.randn(self.T, self.V).log_softmax(-1)

    def brute(self, prefix, full=False):
        total = 0.0
        for path in itertools.product(range(self.V), repeat=self.T):
            seq = collapse(path)
            ok = seq == prefix if full else seq[: len(prefix)] == prefix
            if ok:
                total += math.exp(sum(float(self.lp[t, p]) for t, p in enumerate(path)))
        return math.log(total) if total > 0 else -math.inf

    def test_prefix_scores_match_brute_force(self):
        from asterink_ml.decode import ctc_extend, initial_hyp, Hyp, _lse

        h = initial_hyp(self.lp, 0)
        for prefix in ([1], [1, 1], [1, 2], [2, 1, 2]):
            cur = initial_hyp(self.lp, 0)
            for tok in prefix:
                psi, r_n, r_b = ctc_extend(self.lp, cur, torch.tensor([tok]), 0)
                cur = Hyp(cur.tokens + [tok], 0.0, float(psi[0]), r_n[0], r_b[0])
            self.assertAlmostEqual(cur.ctc, self.brute(prefix), places=4, msg=str(prefix))
            full = float(_lse(cur.r_n[-1], cur.r_b[-1]))
            self.assertAlmostEqual(full, self.brute(prefix, full=True), places=4, msg=f"full {prefix}")

    def test_ctc_prefix_beam_is_exact_with_a_wide_beam(self):
        from asterink_ml.decode import ctc_prefix_beam

        nbest = ctc_prefix_beam(self.lp, beam=200, prune=-1e9)
        for tokens, logp in nbest[:6]:
            self.assertAlmostEqual(logp, self.brute(tokens, full=True), places=4, msg=str(tokens))
        # the best sequence by brute force over all collapsed outputs
        best = {}
        for path in itertools.product(range(self.V), repeat=self.T):
            k = tuple(collapse(path))
            best[k] = best.get(k, 0.0) + math.exp(sum(float(self.lp[t, p]) for t, p in enumerate(path)))
        self.assertEqual(tuple(nbest[0][0]), max(best, key=best.get))

    def test_forced_alignment(self):
        from asterink_ml.decode import ctc_align

        # frames: blank, 1, 1, blank, 2  -> token 1 starts at frame 1, token 2 at frame 4
        lp = torch.full((5, 3), -10.0)
        for t, k in enumerate([0, 1, 1, 0, 2]):
            lp[t, k] = -0.01
        self.assertEqual(ctc_align(lp, [1, 2]), [1, 4])
        self.assertEqual(ctc_align(lp, []), [])


if __name__ == "__main__":
    unittest.main()
