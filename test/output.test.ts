import { test } from "node:test";
import assert from "node:assert/strict";
import { n, PROFILES, toLatex, toMathML } from "../src/index.ts";

const nl = { profile: PROFILES.nl };

test("control words are separated from following letters", () => {
  // Regression from the research engine, which produced "a\Rightarrowb".
  const tree = n.row(n.id("a"), n.op("Rightarrow"), n.id("b"));
  assert.equal(toLatex(tree), "a\\Rightarrow b");
  assert.equal(toLatex(n.row(n.id("pi"), n.id("r"))), "\\pi r");
  assert.equal(toLatex(n.row(n.id("pi"), n.num("2"))), "\\pi2");
});

test("chained relations stay one row", () => {
  // Regression: the research engine wrote "1<x,x<2".
  const tree = n.row(n.num("1"), n.op("lt"), n.id("x"), n.op("le"), n.num("2"));
  assert.equal(toLatex(tree), "1<x\\leq2");
  assert.equal(
    toMathML(tree),
    '<math xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mn>1</mn><mo>&lt;</mo><mi>x</mi><mo>&#x2264;</mo><mn>2</mn></mrow></math>',
  );
});

test("Dutch profile: decimal comma and semicolon lists; tree stays canonical", () => {
  const point = n.group(n.list(n.num("1.5"), n.num("2.5")));
  assert.equal(toLatex(point, nl), "\\left(1{,}5;2{,}5\\right)");
  assert.equal(toLatex(point), "\\left(1.5,2.5\\right)");
  assert.match(toMathML(point, nl), /<mn>1,5<\/mn><mo separator="true">;<\/mo><mn>2,5<\/mn>/);
});

test("fractions, roots and scripts", () => {
  assert.equal(toLatex(n.frac(n.num("1"), n.row(n.id("x"), n.op("plus"), n.num("1")))), "\\frac{1}{x+1}");
  assert.equal(toLatex(n.root(n.id("x"), n.num("3"))), "\\sqrt[3]{x}");
  assert.equal(toLatex(n.scripts(n.id("x"), n.num("2"), n.num("1"))), "x_{1}^{2}");
  assert.equal(toLatex(n.scripts(n.frac(n.num("1"), n.num("2")), n.num("2"))), "{\\frac{1}{2}}^{2}");
  assert.equal(
    toMathML(n.scripts(n.id("x"), null, n.num("1"))),
    '<math xmlns="http://www.w3.org/1998/Math/MathML"><msub><mrow><mi>x</mi></mrow><mrow><mn>1</mn></mrow></msub></math>',
  );
});

test("missing closing fence is shown, not invented", () => {
  const open = n.group(n.id("x"), "(", null);
  assert.equal(toLatex(open), "\\left(x\\right.");
  assert.doesNotMatch(toMathML(open), /\)/);
});

test("unknown parts stay visible", () => {
  assert.equal(toLatex(n.row(n.id("x"), n.op("plus"), n.unknown())), "x+\\boxed{?}");
  assert.match(toMathML(n.unknown()), /<merror><mtext>\?<\/mtext><\/merror>/);
});

test("only standard LaTeX and numeric MathML references", () => {
  const tree = n.row(n.id("e"), n.op("neq"), n.id("i"), n.op("cdot"), n.id("pi"), n.op("minus"), n.id("theta"));
  const latex = toLatex(tree);
  assert.equal(latex, "e\\neq i\\cdot\\pi-\\theta");
  assert.doesNotMatch(latex, /exponentialE|imaginaryI|placeholder/);
  assert.doesNotMatch(toMathML(tree), /&[a-z]+;/i);
});

test("function names and unknown multi-letter names", () => {
  assert.equal(toLatex(n.row(n.id("sin"), n.id("x"))), "\\sin x");
  assert.equal(toLatex(n.id("sgn")), "\\operatorname{sgn}");
});

test("source stroke IDs can be included in MathML", () => {
  const tree = n.row(n.id("x", ["s1", "s 2"]), n.op("plus", ["s3"]));
  assert.match(toMathML(tree, { includeSource: true }), /<mi data-strokes="s1 s%202">x<\/mi><mo data-strokes="s3">\+<\/mo>/);
  assert.doesNotMatch(toMathML(tree), /data-strokes/);
});

test("constructors reject non-canonical input", () => {
  assert.throws(() => n.num("1,5"), RangeError);
  assert.throws(() => n.num("1.2.3"), RangeError);
  assert.throws(() => n.id("x1"), RangeError);
});
