# Changelog

All notable changes are documented here. This project follows [Semantic Versioning](https://semver.org/);
before 1.0 the API may change between minor versions.

## [Unreleased]

### Added

- Shape recognition (`recognizeShapes`, script `shapes`, built-in package `shapes-geometric-v1`): lines,
  dashed lines, arrows, dashed arrows, dot, circle, ellipse, triangle, square, rectangle, rhombus,
  parallelogram, trapezium, quadrilateral, pentagon, hexagon, octagon, polygon, heart, star, cloud and speech
  bubble, each with the clean shape (geometry and SVG path). Measured on synthetic drawings (98% top-1) and on
  real Quick, Draw! drawings (`tools/shapes/quickdraw.ts`: line 90%, triangle 83%, circle 80%, star 79%,
  square 69%, cloud 43%, hexagon 35%, octagon 24%).
- Solids in the same recognizer (`src/shapes/solids.ts`, script `shapes`): cube, cylinder, cone, sphere,
  square and triangular pyramid, hemisphere, frustum and ellipsoid, fitted as clean school drawings with visible
  and hidden lines (`geometry.type` `solid`, `svgHidden` for the dashed lines). Synthetic only so far: 93% top-1, 99% top-3;
  on real flat drawings (Quick, Draw!) they cost 0–2 points.
- Formulas as computable MathJSON (`toMathJson`, `src/output/mathjson.ts`) with the school reading (implicit
  multiplication, `sin 2x`, `sin^2 x`, `log_2 x`, `f(x)`, `e`, `π`, degrees, `:` as division), and
  `src/compute/plot.ts`: `compile` (a function of the variables), `freeVariables` and `plotOf` (function,
  implicit curve, region or equation, with the other letters as parameters). The API gives `math.mathjson`
  and `math.plot`, and `mathjson`/`plot` per alternative; browser modules `/lib/output/mathjson.js` and
  `/lib/compute/plot.js`. `fromLatex` now reads `\left(` … `\right)`.
- Graphs of formulas (`src/compute/graph.ts`, browser module `/lib/compute/graph.js`): `graphSvg` draws a
  plot from `plotOf` as SVG (grid, axes with decimal-comma numbers, a shaded region with a dashed border for
  strict inequalities, both sides of an equation with their meeting points), `graphOf` gives the same as numbers
  (polylines broken at asymptotes, marching-squares curves, solutions including touching points), with
  `standardView`, `zoom` and `pan`. Try-out: *📈 Plot* in "Probeer het" and on the whiteboard, with a slider per
  parameter; the graph follows a corrected formula.
- Cross-sections of solids (`src/shapes/solid3d.ts`, also in `/solid3d.js`): `model3d.sections` (a plane
  through three points in the solid's own coordinates, so it turns with it), drawn by `renderSolid`/`solidSvg`
  (fill, visible and hidden edges); `sectionOf` gives the corners, area and number of sides; `pickPoint` and
  `drawPoint` for clicking points on a solid (corners and edge middles snap). Whiteboard try-out: *Snijvlak
  tekenen* in the 3D editor.
- Fix: a formula is shown as mathematics, not as its LaTeX, whichever reading is chosen (also one changed
  per symbol or typed), in "Probeer het" and on the whiteboard try-out (chip, list of readings, the accepted
  formula on the board, the list below). Every math alternative now carries its `mathml`; for other LaTeX the
  page uses AsterInk's own LaTeX -> MathML code, served as browser modules under `/lib/`.
- Solids come with their 3D model (`geometry.model3d`: kind, sizes, centre, yaw, pitch, roll, projection), for the
  whiteboard to edit; `src/shapes/solid3d.ts` draws a model (visible and hidden lines) and is served as
  `GET /solid3d.js`, so board and AsterInk draw alike. The clean drawing of a solid is now its model's drawing.
  Whiteboard try-out: "3D bewerken" for an accepted solid (sizes, angles, projection, drag to turn).
- Whiteboard try-out: "Vormen" in the recognise menu; one drawing is one shape, the clean shape over the
  sketch while choosing, and on the board in its place after ✓.
- Ink contract with stable stroke IDs and validation (`validateInk`).
- Notation tree with source stroke IDs, plus constructors (`n`).
- Notation profiles `standard` and `nl`.
- LaTeX writer (standard LaTeX only) and MathML Core writer (numeric references only).
- `createRecognizer` with a pluggable `RecognitionModel`, corrections, cancellation and
  explicit statuses.
