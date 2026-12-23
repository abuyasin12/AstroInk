# Shape recognition: drawn shapes, lines, arrows and solids

**Goal:** extend AsterInk with shape recognition: squares, quadrilaterals, rhombi, polygons, trapezoids,
triangles, pentagons, hexagons and octagons, dots, circles, ovals, hearts, stars, clouds, solid and dashed
lines, solid and dashed arrows, speech bubbles, and the solids cube, cylinder, cone, sphere, square and
triangular pyramid, hemisphere, pudding (truncated cone) and ellipsoid.

**Design decisions:**

1. **Output:** candidates with percentages (as for text) and the clean shape: geometry (vertices, centre and
   radii, arrow direction) and an SVG path.
2. **Use:** a separate kind `shapes`, like a script; AsterInk does not separate shapes from text itself.
   Automatic separation can come later.
3. **Order:** 2D first (step 1), then the solids (step 2).
4. **Terms:** *dot* = small (filled) disc or point, *circle* = circle; *square pyramid* = with a square base,
   *triangular pyramid* = with a triangular base (tetrahedron); *pudding* = truncated cone; rectangle and
   parallelogram were added.

## Step 1: 2D, done (7-12-2026)

`src/shapes/` (`recognizeShapes`), built into `loadPackage` as package `shapes-geometric-v1`. No trained
model and no files: pure geometry in TypeScript, ~0.3–0.8 ms per shape in Node. That fits well within the
offline budget (small, fast, also on older hardware).

### How it works

Every hypothesis is fitted to the ink; its **cost** says how far the ink is from the clean shape (0 =
perfect, above ~3 = not this shape, then `status: "none"`). The percentages are a softmax of the costs: the
ranking is right, but they are **not calibrated** (`scoreKind: "geometric_fit"`, `calibrated: false`).

1. **Dot** (`dot`): very small (diagonal ≤ `dotSize`, default 14 units) or filled in (much more ink than the
   outline of the bounding box).
2. **Dashed line / dashed arrow:** three or more short, straight strokes in a chain (coverage 12–93%); two
   strokes meeting at an angle are an arrow head, not dashes.
3. **Arrow:** the longest straight or curved shaft with wings at one end pointing back 12–80°; a head on one
   or both sides (`heads: "end" | "both"`).
4. **Line:** all ink close to one straight line.
5. **Closed shapes:** all strokes joined into one loop (closest ends together; a gap or overshoot when
   closing is absorbed). On the loop, turning angles at two scales give **sharp convex corners** and
   **notches**. From these follow star (five points, as pentagram or outline), cloud (three or more
   notches, no points), heart (one deep notch opposite a point) and speech bubble (a point with notches
   next to it). In addition an **ellipse fit** (circle if the axes are nearly equal) and a **polygon fit**
   (straight lines through the sides, vertices where they meet) compete on their error. Quadrilaterals get
   a kind from their angles, sides and parallelism: square, rectangle, rhombus, parallelogram, trapezoid or
   quadrilateral. Special shapes also have to resemble their own clean outline.
6. **Tidying:** square and rectangle straightened, equal sides where they belong, regular pentagons,
   hexagons and octagons, equilateral triangles; edges and lines within 6° of horizontal or vertical are
   straightened (`snapDegrees`). Triangles report `right`, `equilateral` or `isosceles`.

### Output

`InkResult` as for the other kinds: `text` = the key of the best shape (`"square"`), `confidence`,
`alternatives`, and `shapes`:

```json
{ "status": "proposal", "scoreKind": "geometric_fit", "calibrated": false, "strokeIds": ["s1"],
  "candidates": [{ "shape": "square", "nl": "vierkant", "en": "square", "p": 0.48, "cost": 0.75,
    "geometry": { "type": "polygon", "points": [{"x":100,"y":101}, ...], "regular": true, "properties": [] },
    "svg": "M99.99 100.99 L199.51 100.99 L199.51 200.51 L99.99 200.51 Z" }, ...] }
```

`geometry.type` is `polyline` (line, dashed line; `dashed`), `arrow` (shaft, `heads`, `headLength`,
`dashed`), `ellipse` (`cx, cy, rx, ry, rotation` in degrees, `filled`), `polygon`, `star`, `heart`, `cloud`
or `speech_bubble` (with parameters and `points` of the outline). `svg` is always a path in the coordinates
of the input.

### Measurement on real drawings: Quick, Draw! (8-12-2026)

`node tools/shapes/quickdraw.ts <dir> 1000 --from 1000` on the **raw** drawings of *Quick, Draw!* (Google,
CC BY 4.0; used only as a measurement set, not in the repository; the script header explains how to fetch
them). Only drawings the game itself recognized. Tuned on drawings 0–499 per kind, measured on 1000–1999
(not looked at); results in `analysis/shapes/quickdraw.json`. "Complete" = the drawing closes (Quick, Draw!
stops a drawing as soon as the game guesses it, so many outlines are half).

| kind | correct (all) | correct (complete) | 2D only** | before tuning* | what it became instead |
|---|---|---|---|---|---|
| line | 90% | | 90% | 91% | no shape 8% |
| triangle | 82% | 89% | 83% | 75% | no shape 7%, cone 3%, arrow 3% |
| circle (or oval) | 79% (circle 67%) | 84% | 80% | 75% (circle 42%) | oval 12%, no shape 10% |
| star | 78% | 84% | 79% | 61% | no shape 18% |
| square (or rectangle) | 67% (square 39%) | 72% | 69% | 27% (square 10%) | rectangle 28%, trapezoid 7% |
| hexagon | 35% | 58% | 35% | 26% | no shape 41% (often half), pentagon 9% |
| cloud | 41% | 46% | 43% | 25% | no shape 46%, cone 3% |
| octagon | 23% | 33% | 24% | 16% | polygon 22% (often really seven corners), hexagon 14% |
| zigzag → no shape | 96% | | 98% | 98% | line 1%, pyramid 1% |
| squiggle → no shape | 81% | | 82% | 77% | line 10%, arrow 4% |

\* drawings 0–499, as of 7-12-2026. \*\* step 1, before the solids (8-12-2026): the solids cost 0–2
percentage points on real flat drawings. There is no heart, arrow or speech bubble in Quick, Draw!;
*diamond* there is a gemstone, not a rhombus.

**What was tuned:** a pentagram is compared with the five lines of a pentagram, not with the outline; a
closed shape may fit more roughly if nothing else comes close (cost ≤ 5 and 3 lower than the second; not
for lines and arrows); right angles may be ~15° off, a trapezoid has one pair of sides diverging by ≥ 18°;
square or rectangle by the side ratio (limit ~1.25; drawn squares sit around 1.13); circle down to an axis
ratio of 0.74 (drawn circles: around 0.83); clouds may have pointed bumps; a small dent does not turn a
hexagon into a concave polygon; a very short side (a rounded corner) does not turn a square into a
pentagon; a tail exactly on the seam of the loop is more likely a hook than a speech bubble.

Quick, Draw! drawings were made with a mouse or finger in a few seconds and are often rough.

### Measurement (synthetic)

`node tools/shapes/eval.ts 300 42` (300 drawings per shape, seed 42), results in
`analysis/shapes/synthetic.json`: **flat shapes 98.6% top-1 on average** (with the solids included). The
weakest: quadrilateral (87%; a skewed quadrilateral has to be ~15° off right angles) and speech bubble (93%,
sometimes cone or oval).
`node tools/shapes/render.ts out.png [kind|all|file.ndjson] [count] [seed] [--wrong]` draws an overview (the
sketch in grey, the clean shape in blue), also of Quick, Draw! drawings.

The synthetic drawings (`tools/shapes/synth.ts`) are our own and the thresholds were tuned on them: this
shows that the geometry works, not how good it is on real drawings (see above).

### Not yet

- Heart, arrow, speech bubble, dashed line and the quadrilateral kinds have not been measured on real
  drawings.
- Cloud, hexagon and octagon are weak on real drawings (see the table).
- Dashed closed shapes (a dashed square) are seen as a dashed line.
- A speech bubble with a rectangular body gets an oval body; a rounded rectangle becomes a rectangle or oval.
- Several shapes at once: all ink together counts as one shape.

## Step 2: solids, done (8-12-2026)

Cube, cylinder, cone, sphere, square and triangular pyramid, hemisphere, pudding (truncated cone) and
ellipsoid: `src/shapes/solids.ts`, in the same `recognizeShapes` and the same script `shapes`. The solids
simply compete with the flat shapes.

**Different from the plan: no trained model.** The plan was a small CNN on generated drawings. There are no
real drawings of solids to train or measure on (Quick, Draw! has no cube, cylinder, cone, sphere or
pyramid), and a model trained only on our own generated drawings mostly learns the generator. So geometry
here too: small, fast enough (~100 ms per drawing in Node), offline, and it gives the clean drawing
directly. A model can follow later as a second opinion, once there are real drawings.

### How it works

Every solid is a **tidy little drawing with a few dimensions**, with visible and hidden lines:

- **Round solids** stand upright and are seen slightly from above; round faces are ellipses. Cylinder
  (centre, top, bottom, radius, flatness), cone (apex up or down; the side lines touch the base ellipse),
  pudding (two different ellipses, also as a bucket), sphere (circle with equator), ellipsoid (ellipse with
  equator), hemisphere (dome, or bowl with the flat side up). The back of a base ellipse is hidden.
- **Polyhedra** in any parallel projection: cube (vertex + three edge vectors), square pyramid
  (parallelogram + apex), tetrahedron (four free vertices). Hidden is the vertex inside the outline with its
  edges (always for a cube; for a pyramid seen from above everything can be visible), or for a tetrahedron
  with four corners around, one of the two crossing edges.

For each solid the dimensions are searched (Nelder-Mead, from a few starting positions: from the bounding
box of the ink and from rotated 3D models) that make the drawing fit best, in two directions: all ink must
lie near a line of the solid, and all **visible** lines must be present in the ink (a missing visible line
costs extra). Hidden lines may be dashed, solid or left out; leaving them out costs very little. Ink that is
mostly straight only goes to the polyhedra; ink that mostly curves only to the round solids.

Conversely, a closed **flat** shape must now also explain all ink when there is more than one stroke: ink far
from the outline (an equator in a circle, the base ellipse under a triangle) costs.

### Output

As in step 1, with `geometry.type = "solid"`:

```json
{ "shape": "cylinder", "nl": "cilinder", "p": 0.71, "cost": 1.02,
  "geometry": { "type": "solid", "solid": "cylinder", "visible": [[{"x":280,"y":100}, ...], ...], "hidden": [[...]],
                "params": { "cx": 200, "top": 100, "bottom": 300, "rx": 80, "ry": 25 } },
  "svg": "M280 100 L... ", "svgHidden": "M120 300 L..." }
```

`svg` are the visible lines, `svgHidden` the hidden lines. Tidying: round solids stand straight; for
polyhedra, edges within 6° of horizontal or vertical are straightened, a front face of a cube drawn straight
becomes a square, and a pyramid apex almost above the centre is moved above it.

### The solid in 3D

For a solid the recognition also gives a 3D model: kind, dimensions, orientation and projection
(`geometry.model3d`, drawn by `src/shapes/solid3d.ts`).

**From drawing to model.** Round solids: the tilt follows from the flatness of the ellipse, the height from
the drawn axis divided by its cosine. Polyhedra: the orientation and dimensions (Nelder-Mead over rotation,
tilt, roll and dimensions, also mirrored and for a tetrahedron with every corner as apex) that place the
drawn vertices best and, if the hidden edges were drawn, hide the same edges. A cube with a straight,
square front face and slanted depth edges becomes `oblique`. Without drawn hidden lines (and always for a
cube in which both inner corners are drawn in ink) front and back cannot be told apart (a Necker cube): it
is then taken as seen from above. Test: figures drawn from a model come back with dimensions within 8% and
tilt within 5°.

### Measurement (synthetic only)

`node tools/shapes/eval.ts 60 42` (all 31 shapes; results in `analysis/shapes/synthetic.json`): solids
**93.3% top-1, 99.3% top-3** on average (flat shapes 98.6%). Cube, cylinder, sphere, hemisphere and
ellipsoid 100%, triangular pyramid 90% (otherwise square), pudding 87% (in doubt with trapezoid: no
proposal), square pyramid 85% (otherwise tetrahedron), cone 78% (sometimes triangle). The flat shapes hardly
suffer from it; the speech bubble sometimes becomes a cone (2 of 60).

To avoid losing real flat drawings to solids: a solid without visible lines inside its outline is just its
outline (a flat shape; not for cone and hemisphere), a roughly fitting solid costs double (with 5–8 free
dimensions it would otherwise fit scribbles), and a roughly fitting solid does not block the proposal of a
flat shape.

`tools/shapes/synth3d.ts`: polyhedra are real 3D models in a random orientation (slightly from above) or in
oblique projection; round solids upright with a small tilt; hidden lines dashed, left out or solid; strokes
in random order. Here too: our own drawings, and recognition uses the same kind of models, so this mainly
shows that the fitting works.

**Known weakness:** a square pyramid **without** hidden lines (the back corner left out) looks the same as a
tetrahedron with one edge left out: apex, three corners, five lines. The tetrahedron then often wins; the
pyramid comes second. With a dashed back it goes well. A cone with a very flat base ellipse and no dashed
back resembles a triangle with a curved bottom.

### Not yet

- Measured on real drawings of solids: there are none yet.
- Lying cylinders, cones and puddings (axis not upright); a cuboid becomes "cube".
- Fitting (with the 3D model) takes ~130–180 ms per solid in Node, more on older hardware; within the offline
  budget (1 s), but clearly slower than the flat shapes (< 1 ms).
- A cuboid or an irregular pyramid as its own model.
