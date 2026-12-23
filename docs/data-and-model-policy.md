# Data and model policy

The code of AsterInk is licensed under the PolyForm Noncommercial License 1.0.0 and the model weights AsterInk publishes under CC BY-NC 4.0. Training data and model weights are **separate artifacts
with their own licenses**, because a model can be no more open than the data it was trained on.

## License tiers

| Tier | Data licenses | May be used for | Models trained on it |
|---|---|---|---|
| **Open** | CC0, CC BY 4.0, ODbL 1.0, or equivalent | training, evaluation, redistribution | can be published openly (AsterInk weights: CC BY-NC 4.0) |
| **Non-commercial** | e.g. CC BY-NC-SA 4.0 | evaluation; training only for clearly labelled non-commercial models | must be labelled with the data license; not part of the default package |
| **Research only** | "academic and research purposes" licenses | evaluation and benchmarking only | not published |
| **Unknown / closed** | anything without a clear license, or extracted from products | **nothing** | — |

**ODbL in the open tier.** ODbL 1.0 is share-alike for the *database*: a derived dataset
(e.g. a cleaned or converted copy) that we redistribute must itself be released under ODbL,
with attribution. A model trained on ODbL data is a *Produced Work*: it only needs a notice
naming the source database, so its weights may be released under the model's own license.
The model card lists every ODbL source used.

Examples (always check the current license at the source):

- **HWRT** (Thoma, 2015) and **Detexify** (Kirsch): online handwritten symbols with
  stroke timing, released under ODbL 1.0 → *open* tier.
- **UJI Pen Characters** (v1 and v2): online handwritten characters, CC BY 4.0 → *open* tier.

- **MathWriting** (Google, 2024): online handwritten math in InkML, released under
  CC BY-NC-SA 4.0 → *non-commercial* tier.
- **CROHME** competition data: provided for academic and research purposes, not commercial
  use → *research only* tier. Useful as a public benchmark.

The default AsterInk model must be trained exclusively on **open** tier data. That is why
building an open dataset is a core part of this project.

## Requirements for every dataset

A dataset is accepted only with a [dataset card](templates/DATASET_CARD.md) that states:

- source and collection method;
- license, and for contributed ink: the contributor's explicit consent to that license;
- writer metadata, if any, limited to what is needed (e.g. handedness, device type) and never
  directly identifying;
- the label format and normalization (notation tree / LaTeX / layout graph with stroke IDs);
- known gaps and biases (symbols, notation groups, devices, writing styles).

## Privacy and consent

- Collect only from adults who give explicit, informed consent to publication under the
  stated license. **Do not collect handwriting from minors** through this project.
- Strip names, timestamps tied to identity, IP addresses and device identifiers. Relative
  timing inside a stroke is fine.
- Contributors can ask for removal of their samples; removals are honoured in the next
  dataset release.

## Synthetic data

Synthetic formulas built from open-tier symbol samples (placing handwritten symbols on the
layout of a typeset formula) are open-tier data. The generator, its inputs and its random
seed are published so the data can be reproduced.

## Requirements for every model release

A model is published only with a [model card](templates/MODEL_CARD.md) that states the
training data (with tiers and licenses), the resulting license of the weights, the
evaluation sets and metrics, and known limitations.

_This policy is not legal advice. When in doubt about a license, ask the data owner and
document the answer in the dataset card._
