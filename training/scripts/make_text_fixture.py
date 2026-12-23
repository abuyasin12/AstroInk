"""Fixture for test/textDecode.test.ts: the TypeScript character LM and CTC/LM beam search must
reproduce training/asterink_ml/charlm.py exactly.

    python training/scripts/make_text_fixture.py test/fixtures/text_lm.json
The LM is trained on a few sentences written for this purpose (no dataset text); the CTC
matrices are random with a fixed seed.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.charlm import BOS, CharNgram, ctc_beam_lm  # noqa: E402

TEXT = ["de kat zit op de mat", "de hond ligt in de mand", "een kat en een hond", "op de mat ligt een kat",
        "the cat sat on the mat", "a dog and a cat", "het is een mooie dag", "de dag is mooi"] * 3
ALPHABET = sorted(set("".join(TEXT)))


def main() -> None:
    lm = CharNgram(4).train(TEXT, set(ALPHABET)).prune(60)
    tables = [{h: [lm.tot[k][h], lm.types[k][h], d] for h, d in lm.counts[k].items() if h in lm.tot[k]}
              for k in range(lm.order)]
    data = {"order": lm.order, "alphabet": "".join(ALPHABET), "tables": tables}
    probs = [[BOS * 3 + ctx, c, lm.prob(BOS * 3 + ctx, c)] for ctx, c in
             [("", "d"), ("de ", "k"), ("de ka", "t"), ("the c", "a"), ("xyz", "a"), ("een ho", "n"), ("op de m", "\x03")]]
    itos = ["<blank>"] + ALPHABET
    rng = np.random.default_rng(7)
    cases = []
    for k in range(6):
        T = int(rng.integers(12, 30))
        target = list(TEXT[k][: T // 2])
        logits = rng.normal(0, 1.0, (T, len(itos)))
        for t in range(T):  # a noisy path towards the target, so the LM has something to fix
            j = t // 2
            if t % 2 == 0 and j < len(target):
                logits[t, itos.index(target[j])] += 2.5
            else:
                logits[t, 0] += 2.0
        lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        for alpha, beta in ((0.0, 0.0), (0.8, 0.5)):
            cases.append({"T": T, "V": len(itos), "logp": lp.astype(np.float32).ravel().tolist(), "alpha": alpha,
                          "beta": beta, "beam": 8,
                          "expected": ctc_beam_lm(lp.astype(np.float32), itos, lm if alpha else None, alpha, beta, 8)})
    out = {"lm": data, "itos": itos, "probs": probs, "cases": cases}
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(cases), "cases;", [c["expected"] for c in cases])


if __name__ == "__main__":
    main()
