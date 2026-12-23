# Clean-room rules

AsterInk is written from scratch. These rules keep it that way and protect everyone who uses it.

## Allowed

- Your own code, written from public knowledge: papers, textbooks, open standards (InkML,
  MathML, LaTeX), and this repository's documentation and tests.
- Code under a compatible open license (Apache-2.0, MIT, BSD, ISC), with its license and
  attribution kept in `NOTICE` and the file header.
- Implementing a published algorithm from its paper (e.g. a point-cloud or Protractor-style
  matcher), with a citation in the code. If you start from a reference implementation, its
  license applies.
- Behavioural test cases ("`|x|` must be read as absolute value") derived from observing
  any system.

## Not allowed

- Copying, porting, translating or "rewriting line by line" code from closed, minified,
  decompiled or unclearly licensed sources, including internal research prototypes whose
  origin is unclear.
- Reusing thresholds, constant tables, heuristics lists or template/sample data from such
  sources.
- Code under licenses incompatible with distribution under our license (e.g. GPL) inside this
  repository. A GPL tool may be used externally for comparison, never linked or copied in.
- Handwriting samples or model weights without a documented license
  (see the [data and model policy](data-and-model-policy.md)).

## How we check

- Every commit carries a DCO sign-off.
- Every PR confirms the clean-room checklist.
- New algorithms cite their source in a comment or in `docs/`.
- Maintainers may ask where an approach or constant came from; "from paper X, section Y" or
  "tuned on dataset Z, see notebook" are good answers.
