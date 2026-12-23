import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fromLatex, fromLatexTokens, isIncomplete, n, PROFILES, toLatex, toMathML, tokenizeLatex, walk } from "../src/index.ts";

const nl = PROFILES.nl;

test("tokenizer matches the MathWriting reference example", () => {
  assert.deepEqual(
    tokenizeLatex(String.raw`\frac{\alpha}{2}\begin{matrix}1&0\\0&1\end{matrix}\not\in\mathbb{R}`),
    ["\\frac", "{", "\\alpha", "}", "{", "2", "}", "\\begin{matrix}", "1", "&", "0", "\\\\", "0", "&", "1",
     "\\end{matrix}", "\\not", "\\in", "\\mathbb{R}"],
  );
});

test("the profile decides how separators are read; the tree stays canonical", () => {
  const expected = n.group(n.list(n.num("1.5"), n.num("2.5")));
  assert.deepEqual(fromLatex("(1,5;2,5)", nl), expected);
  assert.deepEqual(fromLatex("(1.5,2.5)"), expected);
  assert.equal(toLatex(fromLatex("(1,5;2,5)", nl), { profile: nl }), "\\left(1{,}5;2{,}5\\right)");
  assert.equal(toLatex(fromLatex("(1,5;2,5)", nl)), "\\left(1.5,2.5\\right)");
});

test("Dutch logarithm notation is stored as log with a subscript base", () => {
  const tree = fromLatex("^{2}log(8)=3", nl);
  assert.deepEqual(tree, n.row(n.scripts(n.id("log"), null, n.num("2")), n.group(n.num("8")), n.op("eq"), n.num("3")));
  assert.equal(toLatex(tree, { profile: nl }), "{}^{2}\\log\\left(8\\right)=3");
  assert.equal(toLatex(tree), "\\log_{2}\\left(8\\right)=3");
  assert.match(toMathML(tree, { profile: nl }), /<mmultiscripts><mi>log<\/mi><mprescripts\/><none\/><mrow><mn>2<\/mn><\/mrow><\/mmultiscripts>/);
  assert.deepEqual(fromLatex("log_{2}(8)=3"), tree);
});

test("structure: fractions, roots, scripts, function names, degrees", () => {
  assert.deepEqual(fromLatex("\\frac{x^{2}}{\\sqrt{3}}"),
    n.frac(n.scripts(n.id("x"), n.num("2")), n.root(n.num("3"))));
  assert.deepEqual(fromLatex("x_{1}^{2}"), n.scripts(n.id("x"), n.num("2"), n.num("1")));
  assert.deepEqual(fromLatex("sin(38^{\\circ})\\approx0,616", nl),
    n.row(n.id("sin"), n.group(n.scripts(n.num("38"), n.sym("circ"))), n.op("approx"), n.num("0.616")));
  assert.deepEqual(fromLatex("\\sqrt[3]{x}"), n.root(n.id("x"), n.num("3")));
  assert.deepEqual(fromLatex("si"), n.row(n.id("s"), n.id("i")), "letters that are no function name stay letters");
});

test("accents, column vectors, absolute value, blackboard bold", () => {
  assert.deepEqual(fromLatex("\\vec{v}"), n.accent("vec", n.id("v")));
  assert.deepEqual(fromLatex("(\\begin{matrix}3\\\\ -2\\end{matrix})"),
    n.group(n.matrix([[n.num("3")], [n.row(n.op("minus"), n.num("2"))]])));
  assert.deepEqual(fromLatex("|AB|"), n.group(n.row(n.id("A"), n.id("B")), "|", "|"));
  assert.match(toMathML(fromLatex("x\\in\\mathbb{R}")), /<mo>&#x2208;<\/mo><mi>&#x211D;<\/mi>/);
  assert.equal(toLatex(fromLatex("\\overline{x}+\\hat{y}")), "\\overline{x}+\\hat{y}");
});

test("missing and unmatched fences stay visible", () => {
  const open = fromLatex("(x+1");
  assert.equal(open.kind, "group");
  assert.equal(isIncomplete(open), true);
  const extra = fromLatex("a)");
  assert.deepEqual(extra, n.row(n.id("a"), n.unknown(")")));
});

test("source strokes travel from tokens to nodes", () => {
  const tree = fromLatexTokens([
    { token: "\\frac", source: ["bar"] }, { token: "{" }, { token: "1", source: ["s1"] }, { token: "2", source: ["s2"] },
    { token: "}" }, { token: "{" }, { token: "x", source: ["s3"] }, { token: "}" },
  ]);
  assert.equal(tree.kind, "fraction");
  assert.deepEqual(tree.source, ["bar"]);
  if (tree.kind === "fraction") {
    assert.deepEqual(tree.numerator, n.num("12", ["s1", "s2"]));
    assert.deepEqual(tree.denominator, n.id("x", ["s3"]));
  }
});

test("every MathWriting token on its own parses to a known node, except incomplete constructs", () => {
  const tokens = JSON.parse(readFileSync(new URL("../analysis/mathwriting/tokens.json", import.meta.url), "utf-8")) as string[];
  const structural = new Set(["{", "}", "^", "_", " ", "&", "\\\\", "\\begin{matrix}", "\\end{matrix}"]);
  // Alone these are incomplete by nature: closing fences without an opener, constructs
  // without their argument, and separators that are not part of a number.
  const incomplete = new Set([")", "]", "\\}", "\\frac", "\\sqrt", "\\vec", "\\hat", "\\tilde", "\\dot",
                              "\\overline", "\\underline", ".", ";"]);
  const unexpected = tokens.filter((t) => !structural.has(t) && !incomplete.has(t))
    .filter((t) => [...walk(fromLatex(t))].some((x) => x.kind === "unknown"));
  assert.deepEqual(unexpected, []);
});

test("every school-math prompt parses without unknown nodes and round-trips in its profile", () => {
  const lines = readFileSync(new URL("../analysis/schoolmath/prompts_v1.jsonl", import.meta.url), "utf-8").trim().split("\n");
  assert.ok(lines.length >= 1000);
  const failures: string[] = [];
  for (const line of lines) {
    const { latex, profile } = JSON.parse(line) as { latex: string; profile: "nl" | "standard" };
    const p = PROFILES[profile];
    const tree = fromLatex(latex, p);
    if ([...walk(tree)].some((x) => x.kind === "unknown")) failures.push(`unknown: ${latex}`);
    // Writing the tree in the same profile and parsing again must give the same tree.
    // \left( / \right) are not MathWriting tokens: strip them (but not the \right of \rightarrow).
    const written = toLatex(tree, { profile: p }).replace(/\\(?:left|right)(?=[()[\]|.]|\\[{}])/g, "").replace(/\{,\}/g, ",");
    const again = fromLatex(written, p);
    if (JSON.stringify(again) !== JSON.stringify(tree)) failures.push(`round trip: ${latex}`);
  }
  assert.deepEqual(failures.slice(0, 10), []);
});
