# AsterInk

**Recognition of handwritten mathematics from digital ink.**

AsterInk turns pen or finger strokes into a structured notation tree, LaTeX and MathML, with
explicit notation profiles (international and Dutch school notation) and a link from every
recognized symbol back to the strokes it came from.

> **Status: pre-alpha.** The contracts, notation tree and output writers work and are tested.
> There is **no recognition model yet**: `createRecognizer()` needs a model that implements
> `RecognitionModel`. See the [roadmap](docs/roadmap.md).

## Why

- **Free for non-commercial use.** Source code under the PolyForm Noncommercial License 1.0.0, model
  weights under CC BY-NC 4.0; training data keeps
  its own license ([data and model policy](docs/data-and-model-policy.md)).
- **Runs locally.** Designed for the browser and Node, without a cloud service.
- **Corrections are first-class.** Every node knows its source stroke IDs; a correction such as
  "these strokes are a 1" is passed to the model as a constraint, not patched in afterwards.
- **Honest output.** There is no "confirmed" status and no fake confidence percentage. The
  recognizer proposes; a person confirms. Unknown parts stay visible.
- **Notation profiles.** `1,5` and `(1,5; 2,5)` in Dutch notation, `1.5` and `(1.5, 2.5)`
  internationally. The tree itself always stores numbers canonically.

## Quick start

Requires Node.js 22.18 or newer.

```bash
npm install
npm test
npm run typecheck
npm run build
```

```ts
import { n, PROFILES, toLatex, toMathML } from "asterink";

// A point written in Dutch notation: (1,5; 2,5)
const point = n.group(n.list(n.num("1.5"), n.num("2.5")));

toLatex(point, { profile: PROFILES.nl }); // "\left(1{,}5;2{,}5\right)"
toLatex(point);                           // "\left(1.5,2.5\right)"
toMathML(point, { profile: PROFILES.nl });
```

Plugging in a model:

```ts
import { createRecognizer, type RecognitionModel } from "asterink";

const recognizer = createRecognizer({ model: myModel, notationProfile: PROFILES.nl });

const result = await recognizer.recognize(
  {
    requestId: "req-1",
    strokes: [{ id: "s1", points: [{ x: 10, y: 20 }, { x: 12, y: 40 }] }],
    corrections: [{ type: "symbol", strokeIds: ["s1"], symbol: "1" }],
  },
  { signal: abortController.signal },
);

result.status;               // "proposal" | "incomplete" | "empty" | "invalid_input" | ...
result.requiresConfirmation; // true only for "proposal"
result.latex;
```

## Project layout

```text
src/
  contract/   ink input (stable stroke IDs, validation) and result types
  notation/   notation tree and notation profiles
  output/     LaTeX and MathML writers
  shapes/     drawn shapes, lines, arrows and solids by geometry, with the clean shape;
              solid3d.ts: a solid's 3D model and drawing (also served as /solid3d.js)
  recognizer.ts  orchestration around a pluggable RecognitionModel
test/         contract and output tests (node:test)
docs/         architecture, data policy, clean-room rules, roadmap, templates
data/         dataset documentation (data itself is published separately)
analysis/     analyses of third-party datasets (scripts and results, no data)
models/       model documentation (weights are published separately)
```

## Documentation

- [Run and test locally, with the web page](docs/running-locally.md)
- [Architecture](docs/architecture.md)
- [Data and model policy](docs/data-and-model-policy.md)
- [Clean-room rules](docs/clean-room.md)
- [Publishing and privacy](docs/publishing.md)
- [Roadmap](docs/roadmap.md)
- [Data source analysis](analysis/data-sources/README.md)
- [Contributing](CONTRIBUTING.md)

## Contributing

Contributions are welcome: code, evaluation tooling, and especially **handwriting samples
under an open license**. Read [CONTRIBUTING.md](CONTRIBUTING.md) first; all commits need a
DCO sign-off and must follow the [clean-room rules](docs/clean-room.md).

## License

Code: [PolyForm Noncommercial License 1.0.0](LICENSE), non-commercial use only. Model weights: [CC BY-NC 4.0](LICENSE-MODELS), non-commercial use only;
the terms of the training data also apply. Third-party portions retain the licenses listed in
[NOTICE](NOTICE), with full license texts in [LICENSES](LICENSES/).
Datasets and model weights carry their own license,
stated in their dataset card or model card.

---

## Nederlands

AsterInk herkent handgeschreven wiskunde uit digitale inkt en levert een notatieboom, LaTeX
en MathML. Het project ondersteunt expliciet de Nederlandse schoolnotatie (decimale komma,
puntkomma als lijstscheiding). De code valt onder de PolyForm Noncommercial License 1.0.0, de modellen onder CC BY-NC 4.0 (beide alleen niet-commercieel). Issues en
discussies in het Nederlands zijn welkom; code, commits en documentatie zijn in het Engels
zodat de internationale community kan meedoen.
