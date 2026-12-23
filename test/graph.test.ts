import { test } from "node:test";
import assert from "node:assert/strict";
import { fromLatex, graphOf, graphSvg, plotOf, standardView, toMathJson, zoom, type Plot } from "../src/index.ts";

const plot = (latex: string): Plot => {
  const p = plotOf(toMathJson(fromLatex(latex)));
  assert.ok(p, latex);
  return p;
};
const V = standardView(400, 300); // -10..10 by -7.5..7.5

test("graph: a function is one line across the view, with its parameters", () => {
  const g = graphOf(plot(String.raw`y=ax+1`), { a: 2 }, V);
  assert.equal(g.curves.length, 1);
  const c = g.curves[0]!;
  for (const p of c.filter((q) => Math.abs(q.y) < 7)) assert.ok(Math.abs(p.y - (2 * p.x + 1)) < 1e-9);
  // without a value a parameter is 1
  const h = graphOf(plot(String.raw`y=ax+1`), {}, V);
  const p = h.curves[0]!.find((q) => Math.abs(q.x - 2) < 0.03)!;
  assert.ok(Math.abs(p.y - (p.x + 1)) < 1e-9);
});

test("graph: breaks at an asymptote and where the function stops", () => {
  const g = graphOf(plot(String.raw`y=\frac{1}{x}`), {}, V);
  assert.equal(g.curves.length, 2, "two branches, no vertical line at x = 0");
  for (const c of g.curves) assert.ok(c.every((p) => p.x < 0) || c.every((p) => p.x > 0));
  const t = graphOf(plot(String.raw`y=\tan x`), {}, V);
  assert.ok(t.curves.length >= 6, "tan: a branch per period");
  const s = graphOf(plot(String.raw`y=\sqrt{x}`), {}, V);
  assert.equal(s.curves.length, 1);
  assert.ok(Math.abs(s.curves[0]![0]!.x) < 1e-6, "√x starts at 0");
});

test("graph: a circle (implicit) is a closed curve of radius 5", () => {
  const g = graphOf(plot(String.raw`x^{2}+y^{2}=25`), {}, V);
  assert.equal(g.curves.length, 1);
  const c = g.curves[0]!;
  for (const p of c) assert.ok(Math.abs(Math.hypot(p.x, p.y) - 5) < 0.05);
  assert.ok(Math.hypot(c[0]!.x - c.at(-1)!.x, c[0]!.y - c.at(-1)!.y) < 1e-6, "closed");
  const line = graphOf(plot("x=3"), {}, V);
  assert.ok(line.curves.length >= 1 && line.curves.flat().every((p) => Math.abs(p.x - 3) < 1e-9), "x = 3 is a vertical line");
});

test("graph: a region is shaded on the right side, its border dashed when strict", () => {
  const g = graphOf(plot(String.raw`y<2x+1`), {}, V);
  assert.equal(g.dashed, true);
  assert.ok(g.region!.length > 0);
  for (const r of g.region!) {
    const x = (r.x0 + r.x1) / 2, y = (r.y0 + r.y1) / 2;
    assert.ok(y < 2 * x + 1 + 0.3, `(${x}, ${y}) is below the line`);
  }
  assert.equal(graphOf(plot(String.raw`y\geq x`), {}, V).dashed, false);
});

test("graph: an equation's answers are where its two sides meet", () => {
  const sol = (latex: string, vals = {}) => graphOf(plot(latex), vals, V).solutions!.map((p) => p.x);
  assert.deepEqual(sol(String.raw`x^{2}=4`), [-2, 2]);
  assert.deepEqual(sol(String.raw`2x+3=7`), [2]);
  assert.deepEqual(sol(String.raw`(x-3)^{2}=0`), [3], "touching counts");
  assert.deepEqual(sol(String.raw`\frac{1}{x}=0`), [], "no answer at a jump");
  assert.deepEqual(sol(String.raw`x^{2}=a`, { a: 9 }), [-3, 3]);
  const g = graphOf(plot(String.raw`x^{2}=4`), {}, V);
  assert.deepEqual([...new Set(g.sides)], [0, 1], "both sides are drawn");
});

test("graph: as SVG, with axes, numbers with a decimal comma when zoomed in", () => {
  const svg = graphSvg(plot(String.raw`y=x^{2}`), {}, V, { width: 400, height: 300 });
  assert.match(svg, /^<svg[^>]*viewBox="0 0 400 300"/);
  assert.match(svg, /<path d="M[^"]+" stroke="#1f6feb"/);
  assert.match(svg, />4</);
  const fine = graphSvg(plot(String.raw`y=x^{2}`), {}, zoom(V, 0.1));
  assert.match(fine, />0,4</);
  assert.doesNotMatch(fine, /0000/, "no rounding noise in the numbers");
  const eq = graphSvg(plot(String.raw`x^{2}=4`), {}, V);
  assert.equal((eq.match(/<circle/g) || []).length, 2);
});
