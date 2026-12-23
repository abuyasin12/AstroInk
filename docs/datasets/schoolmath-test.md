# Dataset card: AsterInk school-math test set (version 1, in collection)

The hard benchmark for the 99 % goal.
**Status:** prompts ready, collection not started.

## Summary

- **License:** CC BY 4.0 (contributors agree to this on the collection page).
- **Tier (see data policy):** open.
- **Size:** target ≥ 1,000 written formulas from ≥ 10 writers, pen and finger.
- **Format:**
  - raw: JSONL exported by `tools/collect`. Each stroke is a list of points
    `[x, y, t_ms_relative, pressure]` in CSS pixels;
  - for evaluation: imported into the cache by `training/scripts/import_collected.py`.
- **Checksums:** to be added per release.

## Collection

- **Source and method:**
  - collection page `tools/collect/index.html`; writers copy a rendered prompt;
  - prompts: `analysis/schoolmath/prompts_v1.jsonl` (1,000 prompts, seed 2026);
  - **the seed 2026 is reserved:** synthetic training data must use another seed and
    excludes every prompt label (`build_open_synthetic.py` enforces both).
- **Consent text shown to contributors** (three separate checkboxes):
  - 18 or older;
  - own handwriting;
  - publication under CC BY 4.0.
- **Age check:** self-declaration (checkbox). The project does not collect from minors.
- **Removed or anonymized fields:**
  - **not stored:** name, IP address, device identifiers and absolute timestamps;
  - **stored:** a self-chosen writer code, optional handedness, pointer type
    (pen / touch / mouse) and canvas size.

## Labels

- **Label format and normalization:** the prompt's LaTeX in MathWriting normalisation,
  with exact MathWriting spacing (`tokens.normalize_spaces`). Every token is in the
  MathWriting vocabulary.
- **Notation profile(s):** `nl` (decimal comma, `;` between coordinates, `:` for division,
  `^{b}log(a)`) and `standard`, about 50/50.
- **Quality control (planned):** each sample is reviewed against its prompt before release.
  Samples where the writer wrote something else are either relabelled or dropped. This
  check is what justifies a 99 % target here; MathWriting estimates 1–2 % wrong labels in
  its own data.

## Coverage and known gaps

- **Categories:** rekenen, algebra, functies, meetkunde/goniometrie, analyse/kans (Dutch
  secondary school and first-year higher education).
- **Known gaps:**
  - no matrices beyond 2-element column vectors;
  - no multi-line derivations;
  - prompts are generated, so phrasing is more regular than real exercises.

## Splits

- Test only. It is never used for training or tuning. Tuning uses MathWriting
  `valid-unseen` and a separate validation slice of the synthetic data.

## Changes and removals

- v1 (2026-11-12): prompts and collection page.
- Removal requests are handled by writer code and honoured in the next release.
