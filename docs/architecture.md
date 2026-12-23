# Architecture

## Pipeline

```mermaid
flowchart LR
    A[Strokes with stable IDs] --> B[Validate and normalize]
    B --> C[Stroke grouping]
    C --> D[Symbol candidates]
    D --> E[Spatial relations]
    E --> F[Notation tree]
    F --> G[LaTeX / MathML writers]
    F --> H[Proposal + corrections in the host app]
```

Each stage has its own typed result, so an error can be attributed to segmentation, symbol
classification or layout instead of being patched with an exception further down.

Today the repository contains stages A, B, F and G plus the orchestration (`createRecognizer`).
Stages C–E live inside a `RecognitionModel`; how a model implements them is its own business,
as long as it returns a notation tree with source stroke IDs.

## Principles

1. **Input is immutable.** `validateInk` returns a frozen deep copy. Stages refer to strokes by ID.
2. **Stable stroke IDs, not indices.** Corrections and source links survive adding, removing
   and reordering strokes.
3. **Corrections are constraints.** A `Correction` ("these strokes are symbol X", "this is a
   subscript of that") is given to the model *before* recognition, so the rest of the formula
   can adapt. Corrections never disable unrelated logic.
4. **Transcription, not interpretation.** The notation tree records what was written. No
   simplification, no evaluation, no guessing of meaning. Unknown parts become `unknown` nodes.
5. **Honest statuses.** `proposal`, `incomplete`, `empty`, `unsupported`, `invalid_input`,
   `cancelled`, `internal_error`. There is no `confirmed`; scores are labelled with their kind
   and whether they are calibrated.
6. **Profiles affect writing only.** Numbers are canonical in the tree (`"1.5"`); profiles
   choose `1,5` or `1.5`, and `;` or `,` between list items.
7. **Standard output.** LaTeX uses standard commands only. MathML uses MathML Core and numeric
   character references, valid in HTML and in strict XML.

## The notation tree

| Node | Meaning |
|---|---|
| `number` | canonical digits with optional `.` |
| `identifier` | variable, Greek letter name, or function name |
| `operator` | `plus`, `minus`, `eq`, `le`, `Rightarrow`, `factorial`, ... |
| `row` | horizontal sequence; relations stay flat (`1 < x < 2` is one row) |
| `group` | fenced content; `close: null` = missing closing fence |
| `fraction`, `root`, `scripts` | two-dimensional structures |
| `list` | list or coordinate; separator chosen by the profile |
| `unknown` | anything not interpreted; always visible |

Every node may carry `source`: the stroke IDs it was recognized from.

## Model interface

```ts
interface RecognitionModel {
  id: string;
  version: string;
  scoreKind: string;      // e.g. "log_probability", "geometric_distance"
  calibrated: boolean;
  recognize(input: { strokes; corrections }, ctx: { signal }): Promise<ModelOutput>;
}
```

Models are distributed separately from this package, each with a [model card](templates/MODEL_CARD.md)
stating its training data and license. This keeps the code license (PolyForm Noncommercial 1.0.0) independent of data licenses.

### Target output for models: a symbol layout graph

For evaluation, models should also be able to export a *symbol layout graph* with stroke
references, the format used by CROHME's LgEval tools. That makes AsterInk results directly
comparable with published research and lets external models plug in.

## Runtime

- Browser: run the recognizer in a Web Worker (ES module worker). Synchronous model code cannot
  be interrupted inside a worker; hard cancellation means terminating and restarting the worker.
- Revisions (`inputRevision`, `contextRevision`) and staleness checks belong to the host
  adapter: the host decides whether a result still applies to the current object.
- Limits (`InkLimits`) bound strokes, points and coordinates. Models must also bound their
  own search (candidates, beam width, time).
