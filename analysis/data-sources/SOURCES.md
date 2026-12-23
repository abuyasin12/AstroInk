# Data sources

Third-party datasets used for analysis. The data itself is **not** in this repository: download
it into `data/raw/<folder>` (ignored by git). Downloaded 2026-11-11 (Detexify 2026-11-12).
All four sources are in the **open** tier of the [data and model policy](../../docs/data-and-model-policy.md).
Before training on a source, write a [dataset card](../../docs/templates/DATASET_CARD.md).

| Folder | Source | License | Archive SHA-256 |
|---|---|---|---|
| `hwrt/` | HWRT database of handwritten symbols, [Zenodo record 50022](https://zenodo.org/records/50022), file `2015-01-28-data.tar` (MD5 `2bf1d089ce65c0a39e57064516f1bd1c`, matches Zenodo) | ODbL 1.0 | `b96feafd71b01f1623997dff3cc8ac4d18628d128cee1b3df1880518bba3ea4a` |
| `detexify/` | [Detexify training data](https://github.com/kirel/detexify-data): [Google Drive folder](https://drive.google.com/drive/folders/0ByuYordD0JBRWXUxRlhEMGtfVVE?resourcekey=0-rYksj_Cs11AMqko9p5swdg) (Google sign-in required), dump of 2016-09-17 | ODbL 1.0 | `a270abcd031582364f6ede1a5dac3f3c3a6cd2d15c2b61f7bb2726b0f716d128` (`detexify.sql.gz`) |
| `uji-pen-v2/` | UJI Pen Characters (Version 2), [UCI dataset 177](https://archive.ics.uci.edu/dataset/177), DOI 10.24432/C5FG8S | CC BY 4.0 | `0881b522911b99d9922820289441b50fd3d307f71cd7f9cc70e86872424a5f90` |
| `uji-pen-v1/` | UJI Pen Characters, [UCI dataset 160](https://archive.ics.uci.edu/dataset/160) | CC BY 4.0 | `06e484103d21ead80ec7675059d3ffe66f39f51bfcb9c77a00fbbfb1c85546dc` |

## Formats

- **hwrt/**: `symbols.csv` (369 classes, `symbol_id;latex;training_samples;test_samples`),
  `train-data.csv` (151,159 rows) and `test-data.csv` (17,074 rows). Delimiter `;`, quote `'`;
  columns `symbol_id;user_id;data;user_agent`. `data` is JSON: a list of strokes, each a list
  of `{x, y, time}` points (time in ms).
- **detexify/**: `detexify.sql.gz` is a PostgreSQL 9.5 dump (~1 GB uncompressed) with one
  table `samples(id, key, strokes json)`: 210,454 samples. `strokes` is a list of strokes of
  `[x, y, t]` triples. `key` maps to `id` in `symbols.json` (1,098 symbols). No writer IDs.
- **uji-pen-v2/**: `ujipenchars2.txt`, 60 writers, 97 characters × 2 repetitions, split into
  40 `trn` and 20 `tst` writers. Points only (no timing), 100 units per millimetre. The
  format is described in `uji2.names`.
- **uji-pen-v1/**: 11 files `UJIpenchars-wNN` in UNIPEN format plus `uji.names`. According
  to `uji2.names`, this is a subset of v2.

## Raw data is kept complete

The raw copies are kept unchanged, including `user_id` and `user_agent` in HWRT (decision
2026-11-12). Those fields are useful for analysis, for example to split by writer or to study
device effects. Data published *from* this project still follows the privacy rules of the
data and model policy.
