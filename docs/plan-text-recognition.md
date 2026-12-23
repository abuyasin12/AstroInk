# Plan: recognition of handwritten text in four scripts

As of 12-11-2026. Status: **plan**, not started yet. Mathematics recognition (phase 3)
comes first.

## Goal

Recognition of handwritten text from pen strokes (online, no OCR of images), with the same principles as
mathematics recognition: run locally, honest output (make uncertainty visible, invent nothing),
corrections as constraints, and an open model without non-commercial data.

| Script | Languages |
|---|---|
| Latin | Dutch, English, Turkish, Spanish, French, Malay, Indonesian |
| Chinese (Han) | Mandarin (simplified; traditional later) |
| Arabic | Arabic, Farsi, Urdu |
| Cyrillic | Russian |

## Inventory of existing online data

Only sources with pen strokes (coordinates per point). Scans of handwriting do not help directly.
Licenses were checked at the source where possible; "unknown" means it could not be established.

### Latin

| Source | Content | License | Track |
|---|---|---|---|
| UJI Pen Characters v2 (already in `data/raw`) | separate letters and digits, incl. á é í ó ú ñ ç | CC BY 4.0 | open |
| HWRT/Detexify (already in `data/raw`) | separate Latin letters | ODbL | open |
| IAM-OnDB | English sentences, 221 writers | non-commercial research only, registration | nc |
| BRUSH (Brown) | 27,649 English samples, 170 writers | non-commercial only | nc |
| DCOH-120K | 39,398 English text lines | CC BY-NC-ND 4.0 | evaluation only |
| IRONOFF (French) | words and digits | unknown | – |
| Turkish | no public online set found | – | – |

Malay and Indonesian use no diacritics; English data covers the letters. Turkish (ç ğ ı İ ö ş ü) and
French (é è ê à â ç œ ë ï …) have no open data. Those characters can be composed from a base letter plus a
separate accent stroke, like `=` and `\ne` in mathematics.

### Chinese

| Source | Content | License | Track |
|---|---|---|---|
| CASIA-OLHWDB 1.x/2.x | over 1 million characters, 3,755+ classes, also text lines | research, registration, no redistribution | nc |
| DCOH-120K | 83,142 Chinese text lines | CC BY-NC-ND 4.0 | evaluation only |
| Make Me a Hanzi | over 9,000 characters with stroke order and a centre line per stroke | Arphic Public License (still to be read in detail) | **open, for synthesis** |

### Arabic script

| Source | Content | License | Track |
|---|---|---|---|
| Online-KHATT | 10,040 Arabic text lines, 623 writers | "free for researchers"; terms not found | probably nc |
| ADAB | Tunisian place names (ICDAR 2009) | research | nc |
| AltecOnDB | large Arabic vocabulary | unknown | – |
| POH-Db (Farsi) | free Persian text, InkML with x, y, time, pressure; grows every six months | AGPL-3.0 | conflicts with our license; ask for another one |
| Urdu | only scanned sets (UNHD, UCOM) | – | – |

### Cyrillic

| Source | Content | License | Track |
|---|---|---|---|
| Russian Handwritings Tracked (Mendeley, DOI 10.17632/3h6h5d7xg2.2) | 2,812 samples, 12 writers: letters, digits, pangram; x, y, time | CC BY 4.0 | open (small) |
| Hershey fonts | vector letters, also Cyrillic | largely public domain, with attribution | aid for synthesis |

### Conclusion of the inventory

- Only Chinese has a lot of online data, and it is non-commercial.
- Open data mostly exists as **separate characters**; for words and sentences we have to synthesize and
  collect ourselves, as with mathematics.
- Arabic script is the biggest gap: joined writing, letters change shape by position, and Urdu uses the
  slanted Nastaliq style. Synthesis from separate letters works poorly there. Collecting our own data is
  necessary.

## Approach: two tracks, as with mathematics

- **open (default):** open separate characters, synthetic text made from them, and our own collection
  (CC BY 4.0). This model may be used anywhere.
- **nc (reference):** IAM-OnDB, BRUSH, CASIA, Online-KHATT; only for comparison and measurement, with the
  label `nc` on the checkpoint.
- Raw data stays complete and unchanged in `data/raw/<source>`; nc data and coordinates from datasets do
  not go into git.

## Adjustment 13-11-2026: collect first

Two findings change the order:

1. The mathematics run `open-v1` (only synthetic formulas from separate symbols) stayed at about 80% CER on
   real handwriting, while the model trained on real formulas (`nc-v1`) reached about 5.4%. Synthesis from
   separate characters is therefore not enough; real examples determine the result.
2. The open Latin sources contain only separate characters: about 170 to 280 samples per letter, no words
   and no cursive writing ([analysis/text-scripts](../analysis/text-scripts/README.md)).

Therefore T1 (collecting) comes before T2 (synthesis). Since 13-11-2026 there are text prompts for the
seven Latin-script languages (`analysis/text-prompts/latin_v1.jsonl`, 170 prompts). Synthesis is only used
for pre-training; the model is fine-tuned on collected real text.

## Adjustment 14-11-2026: new sources assessed

Nine sources were proposed. Per source: what it is and what we do with it.

| Source | Language | Form | License | Decision |
|---|---|---|---|---|
| CASIA OLHWDB 1.x/2.x + ICDAR 2013 test (nlpr.ia.ac.cn) | Chinese | **ink**: 3.9 million separate characters, 52,220 text lines | free for academic research; commercial use paid | **nc model** (`zh`); test on ICDAR 2013 |
| UNIPEN train_r01_v07 (Zenodo 1195803) | mainly English, also German place names | **ink**: characters, 83k words, 8.8k sentences | free for research; training commercial recognizers **allowed**, with the UNIPEN logo in the documentation and no tracing back to writers; do not redistribute the data | **open track**, under those terms |
| PluColl (Zenodo 7894283) | English words, Dutch writers | **ink**: 44,846 words, 43 writers | CC BY 4.0 | **open track** |
| RIMES 2011 lines (Zenodo 10805048) | French | scans: 12,111 lines | CC BY-NC 4.0 | **nc image model** (`rimes`) |
| IBM_UB_2 (cubs.buffalo.edu) | French | ink (InkML) + scans, 200 writers | not stated; on request | requested 14-11-2026: the only French ink |
| SPA-Sentences (vrain.upv.es) | Spanish | scans: 13,691 sentences | not stated; on request | requested 14-11-2026; no public Spanish ink exists |
| Typotheque Handwriting Database | 29 languages, incl. Dutch, Spanish, Turkish, Indonesian | scans of forms, 566 writers | CC BY-SA 4.0; raw data on request | verify access and rights first; useful as a test across many languages |
| VOC/notarial archives (Zenodo 6414086) | Dutch, 17th–19th century | scans, 100 GB | CC BY 4.0 | **do not use**: historical writing does not resemble today's pen input |
| Dysgraphia dataset (Mendeley 39hr8dx76p) | Malay | photos of children's handwriting | CC BY 4.0 | **do not use**: only a dysgraphia yes/no label, no transcriptions, and it concerns children |

KITAB-Bench was also reassessed. It is test data only (200 lines per subset) and so stays out of training.
The source of one subset, Muharaf (public part, CC BY-NC-SA 4.0, 22,092 lines from 19th to 21st century
manuscripts), does go into nc training. KITAB-ADAB and KITAB-Muharaf are added as test sets.

On 14-11-2026 the original pen strokes of Online-KHATT were also requested from the KFUPM authors. Every
request asks whether a model trained on the data may be distributed as open source; the answer decides
between the open and the nc track.

Consequence for the order: Latin can now get an **open** ink model (UNIPEN + PluColl), and Chinese an nc
reference on real strokes.

## Phases

### T0. Sources and licenses

1. Download open sources to `data/raw/`: Russian Handwritings Tracked, Make Me a Hanzi, Hershey fonts
   (UJI and HWRT are already there).
2. Read the Arphic Public License and the Hershey terms; record the decision in
   `docs/data-and-model-policy.md`.
3. Ask the POH-Db authors for a license that fits ours.
4. Request access to nc evaluation sets (IAM-OnDB, BRUSH, CASIA-OLHWDB, Online-KHATT).
5. Analyse each source in `analysis/text-scripts/`, like `analysis/data-sources/` for mathematics.

### T1. Collecting

Text prompts per language:

- Prompts: short sentences, single words, names, numbers and dates, with all diacritics of the language.
  For Arabic script also all letter positions (initial, medial, final, isolated).
- Record per contribution: language, script, writing direction. No names, IP addresses or device IDs; the
  same consent for CC BY 4.0 publication.
- Test sets per language with **different writers** from the training data.
- Priority for Arabic, Farsi and Urdu: there is no alternative.

### T2. Synthesis

| Script | Source of shapes | Construction |
|---|---|---|
| Latin | UJI, HWRT, own letters | letters into words (spacing, baseline, slant), accents as separate strokes |
| Chinese | Make Me a Hanzi (centre lines per stroke) | distort strokes (speed, curvature, joins), characters in a row |
| Cyrillic | Mendeley set, Hershey, shapes shared with Latin (а о е р с х) | as Latin |
| Arabic | own collection (letters per position) | supplementary only; real data remains necessary |

Prompt text from open corpora (e.g. Wikipedia, CC BY-SA). Note: settle the effect of that license on model
weights beforehand.

### T3. Model

- Same input and encoder as for mathematics (B11 features, transformer, CTC/attention).
- Output: Unicode characters (NFC) instead of LaTeX tokens. Writing direction and Arabic letter forms are a
  matter of display, not recognition: the model gives the logical order.
- Vocabulary: Latin + Cyrillic + Arabic together about 300 characters; Chinese 3,500 to 7,000. So one
  shared encoder with a separate output head for Han.
- A language model per language (word list or small n-gram model) during decoding, which can be switched off.
- Keep the contribution per stroke for error analysis, as with mathematics.

### T4. Recognizing the script

See the section below.

### T5. Evaluation

- CER and WER per language, on own test sets with different writers.
- Comparison with nc references where they exist (IAM-OnDB, CASIA, Online-KHATT).
- Separate measurement of script identification: how often the script is determined correctly, and how
  often an uncertain choice is reported honestly.

### Order

1. Latin: English, Malay, Indonesian first; then Dutch, Spanish, French, Turkish.
2. Chinese, thanks to the stroke data.
3. Cyrillic.
4. Arabic, Farsi, Urdu, once there is enough own data.

## How does the system tell the scripts apart?

The difference between the scripts is partly easy and partly impossible in principle from shape alone.

| Distinction | How | Reliability |
|---|---|---|
| Arabic script versus the rest | writing direction: the pen moves left between strokes; long joined strokes with dots above and below | high, after a few words |
| Chinese versus the rest | square blocks of equal size, many short strokes per block, no baseline with ascenders and descenders | high |
| Latin versus Cyrillic | many letters are identical or nearly so (а о е р с х у, and handwritten т and m); the difference is in characteristic letters (ж ш щ и я д л б ы) | low for short text; certain only after recognizing those letters |
| Arabic versus Farsi versus Urdu | same script; the difference is in extra letters (پ چ ژ گ in Farsi, ٹ ڈ ڑ ے in Urdu), word choice and the Nastaliq slant of Urdu | low; really a language question |
| Languages within Latin | only through diacritics and words | low; language question |

### Advice: the given script as the starting point, automatic recognition as a safety net

1. **The given language and script are leading.** That is cheap, fast and reliable, and for the hard cases
   (Latin or Cyrillic, Arabic or Farsi or Urdu) the only certain source.
2. **Automatic script recognition checks what was given.** A small model looks at the first strokes and
   determines the script. If it deviates with high certainty (Arabic ink while Dutch was given), that is
   reported. It does not switch silently.
3. **Report doubt honestly.** For a short word like "сор" or "cop", give both readings with their
   probability instead of guessing. That fits the principle of honest output.
4. **Allow mixed text.** A Dutch sentence with an Arabic name, or a calculation with Greek letters, is
   normal. So no hard choice per document but per word or line, with the given script as preference.
   Technically: one shared encoder and, during decoding, a preference (prior) for the given script rather
   than an exclusion.
5. **Without a given script** it can also be automatic; Latin or Cyrillic and the languages within Arabic
   script are then less certain.

In short: the given script is the starting point, but not the only one. Arabic and Chinese are almost
always recognized correctly by the system itself; Latin or Cyrillic, and the language within a script, it
can only determine for longer text.

## Risks

- **Little open data for sentences:** a model trained on synthesis and separate letters will probably not
  reach the accuracy of one trained on real sentences. Own collection sets the ceiling.
- **Cursive handwriting** (joined writing) is not in separate-letter data. It has to be collected.
- **Licenses:** Arphic, Hershey and the corpora for prompt text still have to be checked in detail for use
  with our license.
- **Size:** four scripts and twelve languages is a lot. Rather one script well than four halfway.

## Sources

- IAM-OnDB: https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database
- BRUSH: https://paperswithcode.com/dataset/brush
- DCOH-120K: https://github.com/scut-dlvclab/dcoh-120k
- IRONOFF (ICDAR 1999): https://bibtex.github.io/ICDAR-1999-Viard-GaudinLBK.html
- Turkish online HWR (Sabancı): https://research.sabanciuniv.edu/id/eprint/1568/
- CASIA-OLHWDB1 (ICDAR 2009): https://bibtex.github.io/ICDAR-2009-WangLYZ.html
- Make Me a Hanzi: https://github.com/skishore/makemeahanzi ; Hanzi Writer (Arphic license): https://github.com/chanind/hanzi-writer
- Online-KHATT: https://pure.kfupm.edu.sa/en/publications/online-khatt-an-open-vocabulary-database-for-arabic-online-text-p/
- AltecOnDB: https://arxiv.org/abs/1412.7626
- ADAB / ICDAR 2009: https://typeset.io/pdf/icdar-2009-online-arabic-handwriting-recognition-competition-2zffb84v4b.pdf
- POH-Db: https://github.com/SLTLabAUT/POH-Db
- Urdu (UNHD): https://link.springer.com/doi/10.1007/s00521-017-3146-x
- Russian Handwritings Tracked: https://data.mendeley.com/datasets/3h6h5d7xg2/2
- Hershey fonts: https://solhsa.com/hershey/ ; license: https://fedoraproject.org/wiki/Licensing/HersheyFontLicense
