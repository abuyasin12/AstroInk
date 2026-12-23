# Analysis: open sources for text recognition

Belongs to [docs/plan-text-recognition.md](../../docs/plan-text-recognition.md), phase T0.

## Latin script: character coverage (`latin_coverage.py` → `latin_coverage.json`)

Sources we already have: UJI Pen Characters v2 (CC BY 4.0, 11,640 samples, 60 writers × 2 repetitions)
and the HWRT/Detexify symbol bank (ODbL, separate letters and digits).

| Language | Characters needed | With open samples | Composable (base letter + accent) | No source |
|---|---|---|---|---|
| English, Malay, Indonesian | 73 | 73 | – | – |
| Spanish | 89 | 89 | – | – |
| Dutch | 91 | 83 | è ë ï ö (and capitals) | – |
| Turkish | 85 | 75 | ç ö ğ ş İ (and capitals) | ı (from i without dot) |
| French | 107 | 77 | à â ç è ê ë î ï ô ù û ÿ (and capitals) | æ œ « » |

There are only **about 170–280 samples** per letter (120 from UJI, plus 50–160 from HWRT/Detexify); `.` and
`,` only from UJI (120). All are **separate characters**: no words, no joins, no cursive writing.

### What this means

- Letter coverage is complete for English, Malay, Indonesian and Spanish; with composition the other
  languages are nearly complete.
- But the mathematics run `open-v1` (13-11-2026) showed that a model trained only on synthetic data from
  separate symbols remains unusable on real handwriting (CER about 80% on MathWriting valid-unseen,
  against 5.4% for the model trained on real formulas). This holds at least as strongly for text: real
  words have joins, varying letter spacing and cursive writing.
- **Conclusion:** for Latin text, collecting real words and sentences is the first step, not the last.
  Synthesis from separate letters only serves as pre-training.
