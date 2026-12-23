# training/

Python tooling to build and measure AsterInk recognition models. The runtime recognizer is
TypeScript (`src/`); trained models are exported (later: ONNX) and plugged in through
`RecognitionModel`.

```text
asterink_ml/
  inkml.py     InkML reader (W3C InkML subset used by MathWriting)
  tokens.py    LaTeX tokenizer compatible with the MathWriting evaluation
  metrics.py   CER, ExpRate, ExpRate<=1/<=2, confusion pairs
scripts/
  profile_mathwriting.py   dataset profile -> analysis/mathwriting/profile.json
tests/         unittest suite
```

Requirements: Python 3.12+, `numpy`.
PNG previews from `build_open_synthetic.py --preview` also need `Pillow`;
image-based training tools use Pillow as well.

```bash
cd training
python -m unittest discover -s tests -t .
python -I scripts/profile_mathwriting.py      # from the repository root, see the script docstring
```

## Pipeline

```bash
# from the repository root; torch lives in training/.venv
python -I training/scripts/build_mathwriting_cache.py          # data/raw -> data/cache (+ valid-unseen ids)
python -I training/scripts/make_schoolmath_prompts.py          # prompts for the school-math test set
training/.venv/Scripts/python training/scripts/train.py --run runs/<name> --train mathwriting/train,mathwriting/synthetic
training/.venv/Scripts/python training/scripts/evaluate.py runs/<name> mathwriting/test
python -I training/scripts/import_collected.py schoolmath/test-v1 <exports>.jsonl   # ink from tools/collect
```

`tools/collect/index.html` is the writing page for the test set: serve the repository root
(`python -m http.server 8000`) and open `http://localhost:8000/tools/collect/`.

## GPU machine (planned)

1. NVIDIA driver; `python -m venv training/.venv`;
   `training/.venv/bin/pip install numpy torch` (CUDA build from pytorch.org).
2. Copy `data/raw/` (≈ 11 GB), or only `data/raw/mathwriting-2024/`, and rebuild the cache
   (`--workers` can go up to the number of cores there).
3. First run (NC track, reference): `--train mathwriting/train,mathwriting/synthetic,mathwriting/symbols`
   with the default model size (d=256, 8 encoder and 3 decoder layers), then `evaluate.py` on
   `mathwriting/test`.

Data is read from `data/raw/` (not in git). See
[analysis/data-sources/SOURCES.md](../analysis/data-sources/SOURCES.md) and the
[data and model policy](../docs/data-and-model-policy.md): MathWriting (CC BY-NC-SA) may be
used for evaluation, and for training only clearly labelled non-commercial models.
