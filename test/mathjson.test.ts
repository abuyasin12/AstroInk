import { test } from "node:test";
import assert from "node:assert/strict";
import { compile, fromLatex, plotOf, toLatex, toMathJson, toMathJsonResult } from "../src/index.ts";

const mj = (latex: string) => toMathJson(fromLatex(latex));

test("MathJSON: the school reading of a formula", () => {
  const cases: [string, unknown][] = [
    [String.raw`y=x^{2}+1`, ["Equal", "y", ["Add", ["Power", "x", 2], 1]]],
    [String.raw`f(x)=2x-3`, ["Equal", ["f", "x"], ["Subtract", ["Multiply", 2, "x"], 3]]],
    [String.raw`\sin 2x`, ["Sin", ["Multiply", 2, "x"]]],
    [String.raw`\sin x\cos x`, ["Multiply", ["Sin", "x"], ["Cos", "x"]]],
    [String.raw`\sin^{2}x`, ["Power", ["Sin", "x"], 2]],
    [String.raw`\sin^{-1}x`, ["Arcsin", "x"]],
    [String.raw`\log_{2}x`, ["Log", "x", 2]],
    [String.raw`^{2}\log x`, ["Log", "x", 2]],
    [String.raw`\frac{x+1}{x-1}`, ["Divide", ["Add", "x", 1], ["Subtract", "x", 1]]],
    [String.raw`\sqrt[3]{x}`, ["Root", "x", 3]],
    [String.raw`|x-2|`, ["Abs", ["Subtract", "x", 2]]],
    [String.raw`e^{-x}`, ["Power", "ExponentialE", ["Negate", "x"]]],
    [String.raw`\pi r^{2}`, ["Multiply", "Pi", ["Power", "r", 2]]],
    [String.raw`3x(x+1)`, ["Multiply", 3, "x", ["Add", "x", 1]]],
    [String.raw`2\cdot-3`, ["Multiply", 2, -3]],
    [String.raw`6:2`, ["Divide", 6, 2]],
    [String.raw`5!`, ["Factorial", 5]],
    [String.raw`20\%`, ["Divide", 20, 100]],
    [String.raw`\sin 30^{\circ}`, ["Sin", ["Degrees", 30]]],
    [String.raw`x_{1}+x_{2}`, ["Add", "x_1", "x_2"]],
    [String.raw`1<x<2`, ["Less", 1, "x", 2]],
    [String.raw`(2,3)`, ["Tuple", 2, 3]],
    [String.raw`\max(x,2)`, ["Max", "x", 2]],
  ];
  for (const [latex, want] of cases) assert.deepEqual(mj(latex), want, latex);
});

test("MathJSON: what cannot be computed gives null, with a reason", () => {
  for (const latex of [String.raw`x\pm1`, String.raw`\int x dx`, String.raw`x+`, String.raw`(x+1`, String.raw`\vec{v}`, String.raw`x\rightarrow2`]) {
    const r = toMathJsonResult(fromLatex(latex));
    assert.equal(r.ok, false, latex);
    assert.ok(!r.ok && r.reason.length > 0);
  }
});

test("MathJSON from AsterInk's own LaTeX (with \\left( and \\right)) is the same", () => {
  for (const latex of [String.raw`2(x+1)^{2}`, String.raw`|x-2|`, String.raw`f(x)=\sqrt{x}`]) {
    const tree = fromLatex(latex);
    assert.deepEqual(toMathJson(fromLatex(toLatex(tree))), toMathJson(tree), toLatex(tree));
  }
});

test("compile: computing with the formula", () => {
  const at = (latex: string, vars: Record<string, number>) => compile(mj(latex)!)(vars);
  assert.equal(at(String.raw`x^{2}+1`, { x: 3 }), 10);
  assert.ok(Math.abs(at(String.raw`\sin 30^{\circ}`, {}) - 0.5) < 1e-12);
  assert.equal(at(String.raw`\log_{2}x`, { x: 8 }), 3);
  assert.equal(at(String.raw`\sqrt[3]{x}`, { x: -8 }), -2);
  assert.ok(Number.isNaN(at(String.raw`\sqrt{x}`, { x: -1 })));
  assert.equal(at(String.raw`5!`, {}), 120);
  assert.equal(at(String.raw`a(x-p)^{2}+q`, { x: 3, a: 2, p: 1, q: 5 }), 13);
  assert.throws(() => compile(mj(String.raw`y=x`)!), /Equal/);
});

test("plotOf: what kind of graph a formula gives", () => {
  const kind = (latex: string) => { const p = plotOf(mj(latex)); return p && { kind: p.kind, ...("variable" in p ? { variable: p.variable } : {}), parameters: p.parameters }; };
  assert.deepEqual(kind(String.raw`y=2x+1`), { kind: "function", variable: "x", parameters: [] });
  assert.deepEqual(kind(String.raw`f(x)=ax^{2}+b`), { kind: "function", variable: "x", parameters: ["a", "b"] });
  assert.deepEqual(kind(String.raw`x^{2}-1`), { kind: "function", variable: "x", parameters: [] });
  assert.deepEqual(kind(String.raw`h(t)=5t^{2}`), { kind: "function", variable: "t", parameters: [] });
  assert.deepEqual(kind(String.raw`x^{2}+y^{2}=r^{2}`), { kind: "implicit", parameters: ["r"] });
  assert.deepEqual(kind(String.raw`x=3`), { kind: "implicit", parameters: [] });
  assert.deepEqual(kind(String.raw`y<2x+1`), { kind: "region", parameters: [] });
  assert.deepEqual(kind(String.raw`x^{2}=4`), { kind: "equation", variable: "x", parameters: [] });
  for (const none of [String.raw`2+3=5`, String.raw`5!`, String.raw`x\pm1`, String.raw`1<x<2`, String.raw`xy`]) assert.equal(kind(none), null, none);
  const r = plotOf(mj(String.raw`y\geq x^{2}`));
  assert.ok(r && r.kind === "region" && r.relation === "GreaterEqual");
  assert.deepEqual(r.zero, ["Subtract", "y", ["Power", "x", 2]]);
});
