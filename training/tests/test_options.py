"""Tests for the decoding/model options of 2026-11-13: grammar, R2L decoder, image view."""
import unittest

try:
    import torch
except ImportError:  # torch lives in training/.venv
    torch = None


class GrammarTest(unittest.TestCase):
    def setUp(self):
        from asterink_ml.grammar import Grammar, learn_rules
        labels = [r"x^{2}", r"\frac{a}{b}", r"\sqrt[3]{x}", r"\sqrt{y}", r"a_{i}^{2}"] * 30
        self.vocab = ["<blank>", "<pad>", "<bos>", "<eos>", "<unk>", "{", "}", "[", "]", "^", "_",
                      r"\frac", r"\sqrt", "x", "a", "b", "i", "y", "2", "3"]
        self.g = Grammar(learn_rules(labels), self.vocab)

    def test_learned_arguments(self):
        self.assertEqual(self.g.r.args[r"\frac"], 2)
        self.assertEqual(self.g.r.args["^"], 1)
        self.assertIn(r"\sqrt", self.g.r.optional)

    def test_accepts_and_rejects(self):
        from asterink_ml.tokens import tokenize
        ok = [r"x^{2}", r"\frac{a}{b}", r"\sqrt[3]{x}", r"a_{i}^{2}", r"{x}"]
        bad = [r"x^{2", r"x^2", r"\frac{a}", r"x}", r"\sqrt[3]x", r"x^"]
        for s in ok:
            self.assertTrue(self.g.check(tokenize(s)), s)
        for s in bad:
            self.assertFalse(self.g.check(tokenize(s)), s)


@unittest.skipIf(torch is None, "torch not installed")
class ModelOptionsTest(unittest.TestCase):
    def _batch(self, vocab):
        import numpy as np
        from asterink_ml.data import collate
        items = []
        for n, lab in ((40, "x^{2}"), (25, r"\frac{a}{b}")):
            f = np.random.rand(n, 7).astype(np.float32) * 5
            s = np.repeat(np.arange(4), n // 4 + 1)[:n]
            items.append((f, s, vocab.encode(lab), lab, "id"))
        return collate(items, vocab.pad)

    def test_reverse_and_image_view_train_and_decode(self):
        from asterink_ml.model import InkRecognizer, ModelConfig
        from asterink_ml.vocab import Vocab
        torch.manual_seed(0)
        vocab = Vocab.from_labels(["x^{2}", r"\frac{a}{b}"])
        for kw in ({"reverse": True}, {"image_view": True}):
            cfg = ModelConfig(vocab_size=len(vocab), d_model=32, enc_layers=1, dec_layers=1, n_heads=2,
                              pad_id=vocab.pad, bos_id=vocab.bos, eos_id=vocab.eos, **kw)
            model = InkRecognizer(cfg)
            b = self._batch(vocab)
            out = model(b["x"], b["lengths"], b["stroke"], b["targets"], b["target_lengths"])
            self.assertTrue(torch.isfinite(out["loss"]), kw)
            out["loss"].backward()
            att, _, _ = model.greedy(b["x"], b["lengths"], b["stroke"], max_out=5)
            self.assertEqual(len(att), 2)

    def test_reverse_flips_decoder_targets_only(self):
        """With reverse=True the decoder must be trained on the reversed sequence."""
        from asterink_ml.model import InkRecognizer, ModelConfig
        torch.manual_seed(0)
        cfg = ModelConfig(vocab_size=12, d_model=16, enc_layers=1, dec_layers=1, n_heads=2, reverse=True)
        model = InkRecognizer(cfg)
        seen = {}
        orig = model.decoder.forward
        model.decoder.forward = lambda tok, mem, mask: (seen.setdefault("in", tok), orig(tok, mem, mask))[1]
        x = torch.randn(1, 20, 7)
        tg = torch.tensor([[5, 6, 7, 1]])  # length 3, then padding
        model(x, torch.tensor([20]), torch.zeros(1, 20, dtype=torch.long), tg, torch.tensor([3]))
        self.assertEqual(seen["in"][0].tolist(), [cfg.bos_id, 7, 6, 5, 1])

    def test_image_view_is_batch_invariant(self):
        """A padded batch gives the same image features as a single ink (padding is not drawn)."""
        from asterink_ml.model import ImageView, ModelConfig
        torch.manual_seed(0)
        iv = ImageView(ModelConfig(d_model=16)).eval()
        torch.nn.init.normal_(iv.proj.weight)  # proj starts at zero (warm start); test the real path
        x = torch.rand(1, 30, 7) * 4
        single = iv(x, torch.tensor([30]))
        batch = torch.cat([x, torch.zeros(1, 10, 7)], 1).repeat(2, 1, 1)
        both = iv(batch, torch.tensor([30, 30]))
        self.assertTrue(torch.allclose(single[0], both[0, :30], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
