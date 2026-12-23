# Roadmap

Milestones are delivered in order; each ends with something usable and measurable.

## M0 — Foundations (current)

- [x] Ink contract with stable stroke IDs and validation
- [x] Notation tree with source links; notation profiles `standard` and `nl`
- [x] LaTeX and MathML writers with regression tests
- [x] `createRecognizer` with pluggable models, corrections, cancellation, explicit statuses
- [ ] InkML reader/writer
- [ ] CI on GitHub Actions, first npm pre-release

## M1 — Evaluation harness

- [ ] Reproducible evaluation script: InkML in, metrics out (expression rate, symbol and
      structure errors per notation group)
- [ ] Symbol layout graph export, compatible with CROHME's LgEval tools
- [ ] Benchmark adapters for public sets (evaluation only, see the data policy)
- [ ] A small open-licensed test set including Dutch notation

## M2 — Open data

- [ ] Web-based collection tool with consent and license choice (adults only)
- [ ] Open symbol sample set; dataset card
- [ ] Synthetic formula generator from open symbol samples

## M3 — Baseline model

- [ ] Simple, explainable baseline (stroke grouping + symbol classifier + layout rules)
      trained on open data only
- [ ] Corrections as constraints in grouping and layout
- [ ] Published results with model card, including where it fails

## M4 — Learned model

- [ ] Stroke-level learned model that keeps stroke attribution (needed for corrections)
- [ ] Browser runtime (e.g. ONNX/WebGPU) within agreed size and latency budgets
- [ ] Calibrated scores where possible

## M5 — Integrations

- [ ] Web Worker adapter and example app
- [ ] Integration guide for whiteboard and editor hosts

## Out of scope (for now)

- Recognition from images or PDFs (a different input type; possibly a separate package)
- Solving, simplifying or checking mathematics (CAS)
