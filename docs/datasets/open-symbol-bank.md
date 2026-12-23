# Dataset card: AsterInk open symbol bank (version 0.1.0)

Built by `training/scripts/build_symbol_bank.py`; summary in
[`analysis/symbols/bank_summary.json`](../../analysis/symbols/bank_summary.json). Not
redistributed yet; it is rebuilt locally from the sources in
[analysis/data-sources/SOURCES.md](../../analysis/data-sources/SOURCES.md).

## Summary

- **License:** derived database of ODbL 1.0 sources (HWRT, Detexify) and CC BY 4.0
  (UJI Pen Characters v2). If redistributed: ODbL 1.0, with attribution to all three sources.
- **Tier (see data policy):** open.
- **Size:** 165,629 isolated hand-written symbols for 236 MathWriting tokens.
  HWRT 125,209 · Detexify 31,660 (after removing 126,856 copies of HWRT samples) · UJI v2 8,760.
- **Format:** strokes of (x, y, t) per sample, scaled to height 1 (flat symbols: a quarter of
  their width), light resampling to ≤ 96 points; label = one MathWriting token.
- **Checksums:** of the sources, see SOURCES.md.

## Collection

- **Source and method:** no new collection. Samples come from three public datasets:
  - HWRT and Detexify: web canvas, mouse, touch or pen;
  - UJI v2: tablet PC with stylus.
- **Consent text, age check:** as handled by the original projects. Not verifiable by us.
- **Removed or anonymized fields:** HWRT `user_agent` is not used. Writer ids are kept as
  pseudonymous identifiers (`hwrt-<user_id>`, `trn_UJI_W01`), only to split by writer.

## Labels

- **Label format and normalization:** source labels are mapped onto MathWriting tokens by
  `asterink_ml/symbolmap.py`. Synonyms are collapsed (`\leq` → `\le`,
  `\mathds{R}` → `\mathbb{R}`, `\textless` → `<`, …). Labels without a MathWriting token
  are dropped. Most of these are fonts (`\mathcal`, `\mathscr`), signs (`\checkmark`,
  `\heartsuit`) or text symbols.
- **Notation profile(s):** not applicable for isolated symbols.
- **Quality control:** none beyond the source projects. HWRT and Detexify contain some
  mislabelled and scribbled samples.

## Coverage and known gaps

- **Covered:** 236 of the 254 MathWriting tokens. The 18 missing tokens are:
  - 9 syntactic tokens (`{ } ^ _ & \\` and space, `\begin/\end{matrix}`);
  - `\mathbb` as a bare token;
  - 8 tokens without samples, which the synthesizer builds from real parts:
    `=`, `\frac`, `\overline`, `\underline`, `\vec`, `\hat`, `\dot`, `\tilde`, `\ne`,
    `\not`.
- **Known gap: basic school symbols are scarce.** `+` has 90 samples (HWRT only). `(`,
  `)`, `,`, `;` and `.` have 120 each (UJI only, 60 writers). Digits and `x` have about 200.
  In contrast, `\int`, `\sum` and `\alpha` have thousands. HWRT and Detexify were built for
  looking up LaTeX symbols, not for ordinary arithmetic.
- **Dots:** UJI writes `.` as a tap of about 0.3 mm. After normalising to height 1 it looks
  like a dash, so the synthesizer gives dots their natural size (B14).
- **Writer diversity:** UJI 60 writers. HWRT about 460 real users, plus a bulk import
  without per-writer ids. Detexify has no writer ids.

## Splits

- **UJI:** split by writer, using its own `trn`/`tst` writers.
- **HWRT real users:** split by writer, via a hash of `user_id` (≈ 10 % test).
- **HWRT bulk import and Detexify:** split **per sample**, because there are no writer ids.
  These splits are therefore **not** writer-independent.
- **Result:** train 146,995, test 18,634. The synthesizer only uses train samples.

## Changes and removals

- 0.1.0 (2026-11-12): first version.
