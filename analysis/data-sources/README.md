# Data source analysis

Profile of the open datasets in [SOURCES.md](SOURCES.md), made on 2026-11-12. All numbers come
from [`profile.json`](profile.json), produced by [`profile_sources.py`](profile_sources.py)
(standard-library Python, read-only):

```bash
python -I analysis/data-sources/profile_sources.py
```

## Conclusion

All four sources are usable for analysis. They are open tier (CC BY 4.0 or ODbL 1.0), share
the same basic form (isolated symbols as strokes of points), and none contained unparseable
rows. The caveats below determine how to combine and split them.

## Files and format

| | HWRT | Detexify | UJI v2 | UJI v1 |
|---|---|---|---|---|
| Files | 3 CSVs, `;`-separated, 1.4 GB | PostgreSQL dump (`.sql.gz`) + `symbols.json` | 1 text file | 11 UNIPEN files, one per writer |
| Stroke format | JSON `{x, y, time}` per point | JSON `[x, y, t]` per point | `POINTS n # x y x y …` | coordinate pairs per `.PEN_DOWN` |
| Samples | 168,233 (151,159 train, 17,074 test) | 210,454 | 11,640 | 1,364 |
| Classes | 369 LaTeX symbols | 1,098 LaTeX symbols | 97 characters | 62 characters |
| Timing per point | yes | yes | no | no |
| Writer | `user_id` + `user_agent` | none | 60 writers, fixed train/test split (40/20) | 11 writers |
| Units | canvas pixels, median symbol ≈ 143×154 | same | 0.01 mm (physical) | same |
| License | ODbL 1.0 | ODbL 1.0 | CC BY 4.0 | CC BY 4.0 |

## Findings

1. **Detexify and HWRT largely overlap.** 126,856 of the 210,454 Detexify samples (60 %) have
   the same shape as an HWRT sample. Shapes were compared on rounded coordinates after
   translation, ignoring time. Detexify adds about 84,000 new samples and 729 extra symbols,
   many of them text or phonetic symbols (`tipa`, `marvosym`, `wasysym`). Deduplicate before
   combining the two, or samples leak from train into test.
2. **HWRT `user_id` is less informative than it looks.** One `user_id` holds 91 % of the
   samples (138,285 in train), and an almost equal number has an empty `user_agent` (138,373).
   This is most likely the bulk Detexify import. That is inferred from the counts; the two
   were not linked row by row. For the remaining ≈13,000 samples (462 writers), the ID and
   the device are usable: Windows 5,110, Android 3,839, Linux 2,293, Mac 1,086, iOS 354
   (train).
3. **The HWRT train/test split is not writer-independent.** 103 of the 118 test writers also
   appear in train.
4. **UJI v1 is probably redundant.** According to `uji2.names`, v1 is a subset of v2. This has
   not been verified by comparing shapes. UJI v2 is balanced (120 samples per character), has
   real, disjoint writers, and is the only source with `,` `;` `(` `)`, which Dutch notation
   needs.
5. **Data quality:**
   - Duration outliers per symbol reach 378,864,471 ms (4.4 days) in HWRT and Detexify; the
     median is ≈2.5 s.
   - Time runs backwards in 193 HWRT and 292 Detexify samples.
   - There are 744 exact duplicate shapes within HWRT and 468 within Detexify.
   - Single-point strokes are common (HWRT 12,002, Detexify 11,866). They are mostly dots,
     so keep them.
6. **The class distribution is skewed.** `\int`, `\sum` and `\alpha` have 2,000–4,000
   samples. The median per symbol is 200 (HWRT train) and 57 (Detexify); the minimum is 4
   (Detexify).

## Missing from every source

- Complete formulas with two-dimensional layout (fractions, scripts, roots). All sources
  contain isolated symbols only.
- Pressure and pen tilt.
- Dutch notation in context, such as `1,5` or `(1,5; 2,5)`.

This confirms the need for the synthetic formula generator and for our own collection
([roadmap](../../docs/roadmap.md), M2).

## Method

- The script streams all files and does not modify the raw data.
- Per sample it measures:
  - the number of strokes and points;
  - width and height;
  - duration;
  - whether time runs backwards;
  - single-point strokes.
- Distributions are reported as min, p50, p95, p99 and max.
- Duplicates are found with an MD5 of the rounded coordinates after translation to the
  origin. Only exact copies count, not near-copies.
