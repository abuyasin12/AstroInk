# Stroke alignment: which ink belongs to which character

For every recognized character or symbol, AsterInk gives the ink it was read from. Whole strokes are in
`strokeIds`. For text, pieces of strokes are also given in `ink`: `{"strokeId", "from", "to"}`, with point
indexes into the stroke.

**The alignment is not verified.** AsterInk derives it from the model; no person has confirmed it. Every
result therefore says `"strokeAlignment": {"method": …, "verified": false}`. Results and corrections
containing strokes are always stored that way. A model must not learn this alignment as a label. The
confirmed text may be used as one.

## Confirmation by the writer

The only alignment that counts as verified is a confirmation by the writer, who is shown the ink of a
character and answers whether it is that character.

- The answer is part of the feedback (`detail.koppelingen`):
  `{woord, teken, tekst, strokeIds, ink, klopt}` (word, character index, text, strokes, ink, correct).
- Each answer is stored with `verified: klopt === true` and `by: "writer"`. A `verified` value sent by a
  client does not count.
- A "no" is kept as a known wrong example.
- Only alignments with `verified: true` may be used as training labels or as a test set.
- **`teken` is the index in the recognized word** (`result.words[woord].chars[teken]`), also when the
  writer later inserts or removes characters (15-11-2026). An inserted character has no ink and so no
  alignment. A removed character is one the model saw where there was none; its ink belongs to the
  neighbours. That correction is sent as an `edit` with `detail.gekozen: "weggehaald"` (removed) and the
  (unverified) `strokeIds`/`ink`.
- **Several answers for the same character.** There can be more than one, for example first yes and then
  no as separate `edit`s. The last answer per (recognition, word, character) counts, by the writer's time
  (`createdAt` of the revision). All answers are kept; whoever builds a dataset takes the last one.

## How it works (`src/text/candidates.ts`, 15-11-2026)

A CTC model fires on one frame per character. For `latin-nc` and the formula models that is at the end of
the character. For `latin-open` and the image models (French, Arabic) it is at the start, and for Arabic
about a quarter into the character.

1. **Start or end** is read off per recognition: where do the peaks fall within their strokes?
2. **Each character owns the frames** from the previous peak to its own peak (end), or from its own peak to
   the next (start).
   - For ink in writing order, a peak that is alone in a stroke stands for that whole stroke.
   - For the Arabic model the boundary shifts 0.45 of the distance to the neighbour (`spike_lead` in the
     manifest).
3. **Whole strokes** (`strokeIds`): a stroke goes to the character with the most frames.
   - Late strokes, such as an i dot or t bar written after the word, are placed by position.
   - A stroke holding the peaks of several characters is shared.
4. **Pieces** (`ink`): only a stroke with the peaks of two or more characters is cut. Each point goes to the
   character that owns its frame. The other strokes stay whole.

The first version split the frames halfway between two peaks and gave every stroke with a frame in that
area to the character. Because the model fires on one side of a character, every letter then got half of
the next one as well.

## Measuring (`training/scripts/eval_stroke_alignment.ts`)

The measurement uses ink for which the character of every point is known.

| Set | What |
|---|---|
| uji-print | Words built from separate letters of UJI Pen Characters v2 (CC BY 4.0), scaled by letter type. For half of the i, j, t, f and x the dot or bar comes after the word. |
| latin-cursive | Joined Latin from the Dancing Script font (OFL) |
| arabic-ruqaa | Arabic from Aref Ruqaa (OFL, ruqʿah: everyday handwriting) |
| arabic-naskh | Arabic from Amiri (OFL, naskh) |
| math | The school mathematics test prompts, written with the test split of the symbol bank |

The font sets are made by `training/scripts/make_font_ink_cases.py`.
- HarfBuzz gives the correct joining forms.
- Each letter becomes a label image.
- The word is thinned to a pen line and converted to strokes.

**Metrics**, per character on examples the model read exactly right:
- the IoU of the assigned points with the character's own points;
- *exact*: IoU = 1, all of its own ink and nothing else;
- *good*: IoU ≥ 0.8;
- the mean IoU.

"Old" is the first version, "new (strokes)" is `strokeIds`, and "new (pieces)" is `ink`.

## Results (15-11-2026, 300 examples per set; `analysis/alignment/results.json`)

| Set | Model | Read correctly | Method | Exact | Good | Mean IoU |
|---|---|---|---|---|---|---|
| uji-print | latin-nc-online | 274 | old | 15.0% | 17.8% | 0.595 |
| | | | new (strokes) | **99.8%** | 100% | **1.000** |
| uji-print | latin-nc-offline | 261 | old | 15.2% | 18.1% | 0.597 |
| | | | new (strokes) | **99.8%** | 100% | **1.000** |
| uji-print | latin-open-offline | 257 | old | 17.1% | 18.3% | 0.590 |
| | | | new (strokes) | **99.3%** | 100% | **1.000** |
| uji-print | french-online | 52 | old | 22.8% | 22.8% | 0.614 |
| | | | new (strokes) | **96.1%** | 96.1% | **0.972** |
| latin-cursive | french-online | 49 | old | 1.8% | 7.6% | 0.477 |
| | | | new (strokes) | 2.2% | 13.4% | 0.492 |
| | | | new (pieces) | 2.7% | **29.0%** | **0.532** |
| arabic-ruqaa | arabic-online | 91 | old | 8.7% | 16.2% | 0.550 |
| | | | new (strokes) | **18.3%** | **33.5%** | 0.629 |
| | | | new (pieces) | 12.9% | 31.1% | **0.666** |
| arabic-ruqaa | arabic-offline | 102 | old | 8.1% | 17.8% | 0.547 |
| | | | new (strokes) | **14.5%** | **30.9%** | 0.610 |
| | | | new (pieces) | 12.0% | 29.2% | **0.657** |
| arabic-naskh* | arabic-online | 163 | old | 12.1% | 23.5% | 0.602 |
| | | | new (strokes) | 20.9% | 39.8% | 0.682 |
| | | | new (pieces) | **21.2%** | **69.0%** | **0.848** |
| arabic-naskh* | arabic-offline | 151 | old | 12.9% | 25.4% | 0.608 |
| | | | new (strokes) | 21.8% | 41.0% | 0.683 |
| | | | new (pieces) | **23.7%** | **70.0%** | **0.856** |
| math | math-online | 158 | old | 48.0% | 50.6% | 0.723 |
| | | | new (strokes) | **93.7%** | **94.7%** | **0.968** |
| math | math-offline | 144 | old | 48.3% | 51.1% | 0.720 |
| | | | new (strokes) | **94.0%** | **94.9%** | **0.969** |

\* `spike_lead` = 0.45 was chosen on the first 80 examples of arabic-naskh (0 / 0.15 / 0.25 / 0.35 /
0.45 / 0.55 / 0.65). Naskh therefore counts as a tuning set; **arabic-ruqaa is the fair test**. For the
Latin and French models 0 remained best (tuned on the first 100 of latin-cursive). On uji-print, pieces
give the same result as whole strokes, the only exception being french-online: 93.4% exact.

## What the numbers do and do not say

- **Separate letters and formulas: solved.** The alignment is nearly always right: 99–100% of Latin
  letters and 94% of symbols.
- **Joined writing: better, not good.**
  - Arabic (ruqʿah, not tuned) goes from a mean IoU of 0.55 to 0.67, and the share of well-aligned letters
    doubles from 16% to 31–34%.
  - Arabic letters overlap horizontally, such as the tail of ى or letter forms leaning over each other. A
    boundary per column can never separate all of them correctly.
- **Joined Latin: too little measured.** The Latin ink models almost never read the font correctly (3–12 of
  300 words), so these numbers say nothing about them. French-online reads 49 words; there the pieces
  double the share of good alignments (13% → 29%).
- **It is font ink, not handwriting.** The ratios between the methods are usable; the absolute numbers are
  not valid for real handwriting.
- **A real test set** is handwriting in which the writer confirms per letter which ink belongs to it.

## Measuring again

```
python -I training/scripts/make_font_ink_cases.py --n 300        # fonts in data/raw/fonts
python -I training/scripts/make_math_alignment_cases.py --n 300
node training/scripts/eval_stroke_alignment.ts --n 300 --json analysis/alignment/results.json
```
