import random
import unittest

import numpy as np

try:
    import torch
except ImportError:  # torch lives in training/.venv
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class ModelTest(unittest.TestCase):
    def test_forward_backward_and_greedy(self):
        from asterink_ml.data import augment, bucket_batches, collate
        from asterink_ml.model import InkRecognizer, ModelConfig
        from asterink_ml.vocab import Vocab

        torch.manual_seed(0)
        vocab = Vocab.from_labels(["x^{2}", r"\frac{a}{b}"])
        cfg = ModelConfig(vocab_size=len(vocab), d_model=32, enc_layers=1, dec_layers=1, n_heads=2,
                          pad_id=vocab.pad, bos_id=vocab.bos, eos_id=vocab.eos)
        model = InkRecognizer(cfg)
        rng = random.Random(0)
        items = []
        for n, lab in ((40, "x^{2}"), (25, r"\frac{a}{b}")):
            f = np.random.rand(n, 7).astype(np.float32)
            s = np.repeat(np.arange(4), n // 4 + 1)[:n]
            items.append((augment(f, s, rng), s, vocab.encode(lab), lab, "id"))
        b = collate(items, vocab.pad)
        out = model(b["x"], b["lengths"], b["stroke"], b["targets"], b["target_lengths"])
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        att, ctc, frames = model.greedy(b["x"], b["lengths"], b["stroke"], max_out=5)
        self.assertEqual(len(att), 2)
        self.assertEqual([len(c) for c in ctc], [len(f) for f in frames])

    def test_stroke_pooling_matches_reference(self):
        """One-hot pooling (export-friendly) equals the straightforward per-stroke mean."""
        from asterink_ml.model import InkRecognizer, ModelConfig

        torch.manual_seed(0)
        enc = InkRecognizer(ModelConfig(vocab_size=10, d_model=16, enc_layers=1, dec_layers=1, n_heads=2)).encoder
        enc.eval()
        x = torch.randn(2, 12, 7)
        lengths = torch.tensor([12, 7])
        stroke = torch.tensor([[0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 3], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
        captured = {}
        enc.stroke_proj.register_forward_hook(lambda m, inp, out: captured.setdefault("pooled", inp[0]))
        enc(x, lengths, stroke)
        xp = torch.nn.functional.pad(x, (0, 0, 0, 4))  # the encoder appends 4 padding points (B17)
        h = enc.sub(enc.inp(xp).transpose(1, 2)).transpose(1, 2)
        sub_len, sub_stroke = (lengths + 1) // 2, stroke[:, ::2]
        for b in range(2):
            for t in range(int(sub_len[b])):
                same = [u for u in range(int(sub_len[b])) if sub_stroke[b, u] == sub_stroke[b, t]]
                ref = h[b, same].mean(0)
                self.assertTrue(torch.allclose(captured["pooled"][b, t], ref, atol=1e-5))

    def test_bucket_batches_respects_budget(self):
        from asterink_ml.data import bucket_batches

        lens = [10, 50, 20, 40, 30, 60]
        batches = bucket_batches(lens, 100, shuffle=False, rng=random.Random(0))
        self.assertEqual(sorted(i for b in batches for i in b), list(range(6)))
        for b in batches:
            self.assertLessEqual(max(lens[i] for i in b) * len(b), 100)


if __name__ == "__main__":
    unittest.main()
