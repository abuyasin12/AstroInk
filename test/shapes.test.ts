import assert from "node:assert/strict";
import { test } from "node:test";
import { loadPackage, recognizeShapes, SHAPES, SHAPES_PACKAGE, type Stroke } from "../src/index.ts";
import { angles, DIMS, pickPoint, renderSolid, rotation, sectionOf, type Model3D } from "../src/shapes/solid3d.ts";
import type { SolidGeometry } from "../src/shapes/solids.ts";
import { evaluate } from "../tools/shapes/eval.ts";

const pts = (xy: readonly (readonly [number, number])[]) => xy.map(([x, y], i) => ({ x, y, t: i * 8 }));
/** Points every `step` units along a polyline. */
function along(corners: readonly (readonly [number, number])[], step = 4): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 1; i < corners.length; i++) {
    const [ax, ay] = corners[i - 1]!, [bx, by] = corners[i]!;
    const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / step));
    for (let k = 0; k < n; k++) out.push([ax + ((bx - ax) * k) / n, ay + ((by - ay) * k) / n]);
  }
  out.push([...corners[corners.length - 1]!] as [number, number]);
  return out;
}
const stroke = (id: string, xy: readonly (readonly [number, number])[]): Stroke => ({ id, points: pts(xy) });

test("no ink: empty", () => {
  const r = recognizeShapes([]);
  assert.equal(r.status, "empty");
  assert.equal(r.candidates.length, 0);
});

test("a slightly crooked square becomes a clean, axis-aligned square", () => {
  const r = recognizeShapes([stroke("s1", along([[100, 102], [200, 98], [203, 199], [101, 201], [100, 102]]))]);
  assert.equal(r.status, "proposal");
  const best = r.candidates[0]!;
  assert.equal(best.shape, "square");
  assert.equal(best.nl, "vierkant");
  assert.equal(best.geometry.type, "polygon");
  const p = (best.geometry as { points: readonly { x: number; y: number }[] }).points;
  assert.equal(p.length, 4);
  const xs = new Set(p.map((q) => Math.round(q.x))), ys = new Set(p.map((q) => Math.round(q.y)));
  assert.equal(xs.size, 2, "two distinct x: the sides are vertical");
  assert.equal(ys.size, 2, "two distinct y: the sides are horizontal");
  assert.match(best.svg, /^M[\d.]+ [\d.]+ L.* Z$/);
  assert.equal(r.scoreKind, "geometric_fit");
  assert.equal(r.calibrated, false);
  assert.ok(Math.abs(r.candidates.reduce((s, c) => s + c.p, 0) - 1) < 0.02);
});

test("a square drawn in four strokes, in different directions", () => {
  const r = recognizeShapes([
    stroke("a", along([[0, 0], [100, 0]])), stroke("b", along([[100, 100], [100, 0]])),
    stroke("c", along([[100, 100], [0, 100]])), stroke("d", along([[0, 2], [0, 100]])),
  ]);
  assert.equal(r.candidates[0]!.shape, "square");
  assert.deepEqual(r.strokeIds, ["a", "b", "c", "d"]);
});

test("circle, ellipse, line, arrow and dot", () => {
  const ring = (rx: number, ry: number) => Array.from({ length: 73 }, (_, i) => [300 + rx * Math.cos(i * Math.PI / 36), 300 + ry * Math.sin(i * Math.PI / 36)] as const);
  const c = recognizeShapes([stroke("s", ring(80, 80))]).candidates[0]!;
  assert.equal(c.shape, "circle");
  assert.equal(c.geometry.type, "ellipse");
  assert.ok(Math.abs((c.geometry as { rx: number }).rx - 80) < 3);
  assert.equal(recognizeShapes([stroke("s", ring(120, 50))]).candidates[0]!.shape, "ellipse");

  const line = recognizeShapes([stroke("s", along([[10, 50], [300, 58]]))]).candidates[0]!;
  assert.equal(line.shape, "line");
  const lp = (line.geometry as { points: readonly { y: number }[] }).points;
  assert.equal(lp[0]!.y, lp[1]!.y, "nearly horizontal lines are straightened");

  const arrow = recognizeShapes([stroke("shaft", along([[0, 0], [300, 0]])), stroke("head", along([[260, -25], [300, 0], [260, 25]]))]).candidates[0]!;
  assert.equal(arrow.shape, "arrow");
  const g = arrow.geometry as { type: string; points: readonly { x: number }[]; heads: string };
  assert.equal(g.heads, "end");
  assert.ok(g.points[g.points.length - 1]!.x > g.points[0]!.x, "the shaft ends at the head");

  assert.equal(recognizeShapes([stroke("s", along([[0, 0], [4, 3], [8, 0]]))]).candidates[0]!.shape, "dot");
});

test("dashed line and dashed arrow", () => {
  const dashes = [0, 1, 2, 3, 4].map((i) => stroke(`d${i}`, along([[i * 60, 0], [i * 60 + 35, 0]])));
  assert.equal(recognizeShapes(dashes).candidates[0]!.shape, "dashed_line");
  const r = recognizeShapes([...dashes, stroke("v", along([[290, -22], [320, 0], [290, 22]]))]);
  assert.equal(r.candidates[0]!.shape, "dashed_arrow");
  assert.equal((r.candidates[0]!.geometry as { dashed: boolean }).dashed, true);
});

test("a star drawn as a pentagram (five lines through the middle), slightly wobbly", () => {
  const tip = (k: number) => [200 + 100 * Math.cos(-Math.PI / 2 + (k * 4 * Math.PI) / 5) + (k % 2) * 3, 200 + 100 * Math.sin(-Math.PI / 2 + (k * 4 * Math.PI) / 5) - (k % 3) * 2] as const;
  const r = recognizeShapes([stroke("s", along([0, 1, 2, 3, 4, 5].map((k) => tip(k % 5))))]);
  assert.equal(r.status, "proposal");
  assert.equal(r.candidates[0]!.shape, "star");
});

test("a hand-drawn square that is a little too wide and crooked is still a square, not a trapezium", () => {
  const r = recognizeShapes([stroke("s", along([[0, 0], [112, 6], [108, 104], [-4, 100], [0, 0]]))]);
  assert.equal(r.candidates[0]!.shape, "square");
});

test("a squiggle is no shape: status none", () => {
  const xy = Array.from({ length: 120 }, (_, i) => [i * 4, 40 * Math.sin(i / 6)] as const);
  assert.equal(recognizeShapes([stroke("s", xy)]).status, "none");
});

test("synthetic drawings: every 2D shape is recognised (seed not used for tuning)", () => {
  const res = evaluate(15, 11, SHAPES.filter((s) => s.dim === 2).map((s) => s.kind));
  assert.ok(res.top1 >= 0.93, `mean top-1 ${res.top1}`);
  for (const row of res.rows) assert.ok(row.top3 >= 0.8, `${row.kind}: top-3 ${row.top3} (${row.confusions.join(", ")})`);
});

test("synthetic drawings: every solid is recognised (seed not used for tuning)", () => {
  const res = evaluate(8, 11, SHAPES.filter((s) => s.dim === 3).map((s) => s.kind));
  assert.ok(res.top1 >= 0.8, `mean top-1 ${res.top1}`);
  for (const row of res.rows) assert.ok(row.top3 >= 0.75, `${row.kind}: top-3 ${row.top3} (${row.confusions.join(", ")})`);
  assert.ok(res.msPerShape < 400, `${res.msPerShape} ms per solid`);
});

test("a cylinder and a cube: the clean drawing with the hidden lines apart", () => {
  const ell = (cx: number, cy: number, t0: number, t1: number) => Array.from({ length: 25 }, (_, i) => {
    const t = t0 + ((t1 - t0) * i) / 24;
    return [cx + 80 * Math.cos(t), cy + 25 * Math.sin(t)] as const;
  });
  const dashes = (pts: readonly (readonly [number, number])[]) => pts.flatMap((_, i) => (i % 6 === 0 && i + 3 < pts.length ? [pts.slice(i, i + 4)] : []));
  const cyl = recognizeShapes([
    stroke("top", ell(200, 100, 0, 2 * Math.PI)), stroke("front", ell(200, 300, 0, Math.PI)),
    ...dashes(ell(200, 300, Math.PI, 2 * Math.PI)).map((d, i) => stroke(`h${i}`, d)),
    stroke("l", along([[120, 100], [120, 300]])), stroke("r", along([[280, 100], [280, 300]])),
  ]);
  const c = cyl.candidates[0]!;
  assert.equal(c.shape, "cylinder");
  assert.equal(c.nl, "cilinder");
  assert.equal(c.geometry.type, "solid");
  const g = c.geometry as { readonly visible: readonly unknown[]; readonly hidden: readonly unknown[]; readonly params: Readonly<Record<string, number>> };
  assert.equal(g.hidden.length, 1, "the back of the bottom ellipse is hidden");
  assert.ok(Math.abs(g.params.rx! - 80) < 8 && Math.abs(g.params.bottom! - g.params.top! - 200) < 15);
  assert.match(c.svgHidden ?? "", /^M/);

  // a cube in oblique projection: front square, back square up and to the right, hidden edges dashed
  type XY = readonly [number, number];
  const F: XY[] = [[100, 300], [300, 300], [300, 100], [100, 100]];
  const B: XY[] = F.map(([x, y]) => [x + 80, y - 60]);
  const [f0, f1, f2, f3] = F as [XY, XY, XY, XY], [b0, b1, b2, b3] = B as [XY, XY, XY, XY];
  const dashed = (a: XY, b: XY, k: number) => [0, 1, 2].map((j) => stroke(`h${k}${j}`, along([
    [a[0] + ((b[0] - a[0]) * j) / 3, a[1] + ((b[1] - a[1]) * j) / 3], [a[0] + ((b[0] - a[0]) * (j + 0.5)) / 3, a[1] + ((b[1] - a[1]) * (j + 0.5)) / 3]])));
  const cube = recognizeShapes([
    stroke("front", along([f0, f1, f2, f3, f0])), stroke("top", along([f3, b3, b2, f2])), stroke("right", along([f1, b1, b2])),
    ...dashed(b0, f0, 0), ...dashed(b0, b1, 1), ...dashed(b0, b3, 2),
  ]);
  assert.equal(cube.candidates[0]!.shape, "cube");
  const cg = cube.candidates[0]!.geometry;
  assert.equal(cg.type === "solid" ? cg.hidden.length : -1, 3, "three hidden edges");
});

/** A solid drawn from its 3D model: the visible lines as strokes, the hidden ones dashed. */
function drawn3d(m: Model3D): Stroke[] {
  const r = renderSolid(m), out: Stroke[] = [];
  r.visible.forEach((l, i) => out.push(stroke(`v${i}`, along(l.map((p) => [p.x, p.y] as const)))));
  r.hidden.forEach((l, i) => {
    const ps = along(l.map((p) => [p.x, p.y] as const), 2);
    for (let k = 0; k + 6 < ps.length; k += 12) out.push(stroke(`h${i}-${k}`, ps.slice(k, k + 7)));
  });
  return out;
}
const near = (a: number, b: number, tol: number, what: string) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

test("every solid comes with its 3D model, and its clean drawing is that model's drawing", () => {
  const r = recognizeShapes(drawn3d({ solid: "frustum", center: { x: 300, y: 300 }, dims: { radiusTop: 60, radiusBottom: 100, height: 180 }, yaw: 0, pitch: 20, roll: 0, projection: "orthographic" }));
  const solids = r.candidates.filter((c) => c.geometry.type === "solid");
  assert.ok(solids.length >= 2);
  for (const c of solids) {
    const g = c.geometry as SolidGeometry;
    assert.deepEqual(Object.keys(g.model3d.dims).sort(), [...DIMS[g.model3d.solid]].sort(), c.shape);
    const d = renderSolid(g.model3d);
    assert.equal(g.visible.length, d.visible.length, c.shape);
    assert.equal(g.hidden.length, d.hidden.length, c.shape);
  }
});

test("3D models back: sizes and pose of a drawn cube, cylinder, cone, pyramid and hemisphere", () => {
  const c = { x: 300, y: 300 }, o = "orthographic" as const;
  const cases: Model3D[] = [
    { solid: "cube", center: c, dims: { edge: 160 }, yaw: 30, pitch: 25, roll: 0, projection: o },
    { solid: "cylinder", center: c, dims: { radius: 80, height: 200 }, yaw: 0, pitch: 20, roll: 0, projection: o },
    { solid: "cone", center: c, dims: { radius: 90, height: 200 }, yaw: 0, pitch: 18, roll: 0, projection: o },
    { solid: "square_pyramid", center: c, dims: { base: 160, height: 170 }, yaw: 25, pitch: 20, roll: 0, projection: o },
    { solid: "hemisphere", center: c, dims: { radius: 110 }, yaw: 0, pitch: 25, roll: 0, projection: o },
    { solid: "cube", center: c, dims: { edge: 160 }, yaw: 0, pitch: 0, roll: 0, projection: "oblique", oblique: { angle: 40, depth: 0.5 } },
  ];
  for (const m of cases) {
    const best = recognizeShapes(drawn3d(m)).candidates[0]!;
    assert.equal(best.shape, m.solid);
    const got = (best.geometry as SolidGeometry).model3d;
    assert.equal(got.projection, m.projection, m.solid);
    for (const [k, v] of Object.entries(m.dims)) near(got.dims[k]!, v, 0.08 * v, `${m.solid} ${k}`);
    near(got.pitch, m.pitch, 5, `${m.solid} pitch`);
    near(got.center.x, c.x, 8, `${m.solid} centre`); near(got.center.y, c.y, 8, `${m.solid} centre`);
    if (m.solid === "cube" || m.solid === "square_pyramid") near(Math.abs(got.yaw), Math.abs(m.yaw), 5, `${m.solid} yaw`); // (mirror image: same drawing)
    if (m.oblique) { near(got.oblique!.angle, m.oblique.angle, 5, "oblique angle"); near(got.oblique!.depth, m.oblique.depth, 0.06, "oblique depth"); }
  }
});

test("an edited 3D model draws anew: turned, tilted, upside down", () => {
  const cube: Model3D = { solid: "cube", center: { x: 0, y: 0 }, dims: { edge: 100 }, yaw: 30, pitch: 25, roll: 0, projection: "orthographic" };
  const seg = (ls: readonly (readonly unknown[])[]) => ls.reduce((s, l) => s + l.length - 1, 0);
  for (const pose of [{}, { yaw: -50 }, { pitch: -30 }, { roll: 20 }]) {
    const d = renderSolid({ ...cube, ...pose });
    assert.equal(seg(d.visible), 9, JSON.stringify(pose)); assert.equal(seg(d.hidden), 3, JSON.stringify(pose));
  }
  // a cone the right way up shows half its base dashed; upside down (pitch - 180), seen from above, all of it
  const cone: Model3D = { solid: "cone", center: { x: 0, y: 0 }, dims: { radius: 50, height: 120 }, yaw: 0, pitch: 20, roll: 0, projection: "orthographic" };
  assert.ok(renderSolid(cone).hidden.length === 1);
  assert.equal(renderSolid({ ...cone, pitch: -160 }).hidden.length, 0);
  // the angles survive a round trip through the matrix
  const a = angles(rotation(35, -20, 12));
  near(a.yaw, 35, 1e-6, "yaw"); near(a.pitch, -20, 1e-6, "pitch"); near(a.roll, 12, 1e-6, "roll");
});

test("catalogue: all requested shapes, flat and solid, all available", () => {
  const nl = SHAPES.map((s) => s.nl);
  for (const n of ["vierkant", "ruit", "trapezium", "driehoek", "vijfhoek", "zeshoek", "achthoek", "cirkel", "ovaal", "hartje",
    "ster", "wolkje", "stippellijn", "gestippelde pijl", "praatballon", "kubus", "cilinder", "kegel", "bol", "halve bol"])
    assert.ok(nl.includes(n), n);
  assert.ok(SHAPES.every((s) => s.available));
  for (const n of ["vierzijdige piramide", "pudding (afgeknotte kegel)", "ovale bol"]) assert.ok(nl.includes(n), n);
});

test("the built-in shapes package gives an InkResult", async () => {
  const none = () => { throw new Error("no files"); };
  const rec = await loadPackage(SHAPES_PACKAGE, { session: none, json: none, tensor: none });
  const r = await rec.recognize([stroke("s1", along([[0, 0], [200, 0], [100, 170], [0, 0]]))]);
  assert.equal(r.script, "shapes");
  assert.equal(r.text, "triangle");
  assert.equal(r.calibrated, false);
  assert.equal(r.shapes?.candidates[0]?.shape, "triangle");
  assert.deepEqual(r.shapes?.candidates[0]?.geometry.type, "polygon");
  assert.ok(r.alternatives.every((a) => a.text !== "triangle"));
  assert.equal(r.strokeAlignment.verified, false);
});

test("cross-sections: the shape and area of a plane through a solid, drawn with the solid", () => {
  const m = (solid: Model3D["solid"], dims: Record<string, number>): Model3D =>
    ({ solid, dims, center: { x: 200, y: 200 }, yaw: 30, pitch: 20, roll: 0, projection: "orthographic" });
  const cube = m("cube", { edge: 100 });
  const sec = (mm: Model3D, ...points: [number, number, number][]) => sectionOf(mm, { points });
  const check = (s: ReturnType<typeof sectionOf>, sides: number, area: number, tol = 0.002) => {
    assert.ok(s, "a section");
    assert.equal(s.sides, sides);
    assert.ok(Math.abs(s.area - area) <= tol * area, `area ${s.area} ≈ ${area}`);
  };
  check(sec(cube, [-1, 0, -1], [1, 0, -1], [1, 0, 1]), 4, 100 * 100); // square
  check(sec(cube, [1, 1, -1], [-1, 1, 1], [1, -1, 1]), 3, (Math.sqrt(3) / 4) * 20000); // equilateral triangle
  check(sec(cube, [1, 0, -1], [0, 1, -1], [-1, 1, 0]), 6, ((3 * Math.sqrt(3)) / 2) * 5000); // regular hexagon
  check(sec(cube, [-1, -1, -1], [1, 1, -1], [1, 1, 1]), 4, 100 * 100 * Math.SQRT2); // diagonal rectangle
  check(sec(m("cylinder", { radius: 50, height: 100 }), [0, 0, 0], [1, 0, 0], [0, 0, 1]), 0, Math.PI * 2500, 0.005); // circle
  check(sec(m("cone", { radius: 50, height: 100 }), [0, 0, 0], [0, 1, 0], [1, 0, 0]), 3, 5000); // triangle through the axis
  check(sec(m("sphere", { radius: 50 }), [0, 0, 0], [1, 0, 0], [0, 0, 1]), 0, Math.PI * 2500, 0.005); // great circle
  check(sec(m("square_pyramid", { base: 100, height: 100 }), [-1, 0, -1], [1, 0, -1], [1, 0, 1]), 4, 50 * 50);
  assert.equal(sec(cube, [-1, 5, -1], [1, 5, -1], [1, 5, 1]), null, "a plane beside the solid");
  assert.equal(sec(cube, [0, 0, 0], [1, 1, 1], [-1, -1, -1]), null, "three points on a line");

  // drawn: the hexagon is filled, part of its edge on the faces toward the viewer, part hidden
  const r = renderSolid({ ...cube, sections: [{ points: [[1, 0, -1], [0, 1, -1], [-1, 1, 0]] }] });
  assert.equal(r.sections.length, 1);
  assert.equal(r.sections[0]!.fill.length, 6);
  assert.ok(r.sections[0]!.visible.length && r.sections[0]!.hidden.length);
  // and it turns with the solid
  const r2 = renderSolid({ ...cube, yaw: 70, sections: [{ points: [[1, 0, -1], [0, 1, -1], [-1, 1, 0]] }] });
  assert.notDeepEqual(r2.sections[0]!.fill, r.sections[0]!.fill);

  // picking: a click near a drawn corner snaps to it, in the middle of the drawing gives the front face, outside nothing
  const corner = renderSolid(cube).visible.flat()[0]!;
  const p = pickPoint(cube, { x: corner.x + 3, y: corner.y - 2 });
  assert.ok(p && p.every((c) => Math.abs(Math.abs(c) - 1) < 1e-9), "a corner of the cube");
  const front = pickPoint(cube, { x: 200, y: 200 });
  assert.ok(front && front.some((c) => Math.abs(Math.abs(c) - 1) < 1e-9), "on a face");
  assert.equal(pickPoint(cube, { x: 0, y: 0 }), null);
});
