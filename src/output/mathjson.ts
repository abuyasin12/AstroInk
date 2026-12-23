import type { NotationNode, OperatorName } from "../notation/tree.ts";
import { LATEX_FUNCTIONS } from "./symbols.ts";

/**
 * The notation tree as a computable formula: MathJSON (the JSON form of the Cortex Compute Engine), e.g.
 * `y = x^2 + 1` -> `["Equal", "y", ["Add", ["Power", "x", 2], 1]]`.
 *
 * Unlike the tree, this is a reading of what the formula means, with the school conventions:
 * - implicit multiplication (`2x`, `2(x+1)`, `x y`) binds tighter than `×`, `·`, `:` and `/`;
 * - `sin x`, `sin 2x` and `sin(x)` apply sin to what follows (up to the next operator or function);
 *   `sin^2 x` is `(sin x)^2`, `sin^{-1} x` is arcsin x, `log_2 x` and `^2log x` are the log with base 2;
 * - `f(x)`, `g(x)`, `h(x)` are function applications, any other letter before brackets multiplies;
 * - `e` is Euler's number, `π` is pi, `30°` is degrees; `:` is division (as in Dutch schools);
 * - `x_1` is a variable named "x_1".
 * Not computable (null, with a reason): unknown or incomplete parts, ±, limits, sums, integrals,
 * derivatives, matrices, vectors and arrows.
 */
export type MathJson = number | string | readonly [string, ...MathJson[]];

export type MathJsonResult = { readonly ok: true; readonly expr: MathJson } | { readonly ok: false; readonly reason: string };

class NotComputable extends Error {}
const no = (reason: string): never => { throw new NotComputable(reason); };

/** The formula as MathJSON, or why it cannot be computed. */
export function toMathJsonResult(node: NotationNode): MathJsonResult {
  try {
    return { ok: true, expr: expr(node) };
  } catch (e) {
    if (e instanceof NotComputable) return { ok: false, reason: e.message };
    throw e;
  }
}

/** The formula as MathJSON; null when it cannot be computed. */
export function toMathJson(node: NotationNode): MathJson | null {
  const r = toMathJsonResult(node);
  return r.ok ? r.expr : null;
}

const HEAD: Readonly<Record<string, string>> = {
  sin: "Sin", cos: "Cos", tan: "Tan", cot: "Cot", sec: "Sec", csc: "Csc",
  arcsin: "Arcsin", arccos: "Arccos", arctan: "Arctan",
  sinh: "Sinh", cosh: "Cosh", tanh: "Tanh", coth: "Coth",
  log: "Log", ln: "Ln", exp: "Exp", max: "Max", min: "Min", gcd: "GCD",
};
const INVERSE: Readonly<Record<string, string>> = { sin: "Arcsin", cos: "Arccos", tan: "Arctan" };
const RELATION: Partial<Record<OperatorName, string>> = {
  eq: "Equal", neq: "NotEqual", lt: "Less", gt: "Greater", le: "LessEqual", ge: "GreaterEqual", approx: "Approx",
};
/** Letters used as function names: f(x) applies f; any other letter before brackets multiplies. */
const FUNCTION_LETTERS = new Set(["f", "g", "h"]);

/** A node on its own (not a row). */
function expr(node: NotationNode): MathJson {
  switch (node.kind) {
    case "row": return row(node.children);
    case "number": return Number(node.value);
    case "identifier": {
      if (LATEX_FUNCTIONS.has(node.name)) return no(`${node.name} zonder argument`);
      return variable(node.name);
    }
    case "group": {
      if (node.close === null) return no("haakje niet gesloten");
      if (node.open === "|") return ["Abs", expr(node.body)];
      if (node.body.kind === "list") return ["Tuple", ...node.body.items.map(expr)];
      return expr(node.body);
    }
    case "fraction": return ["Divide", expr(node.numerator), expr(node.denominator)];
    case "root": return node.index ? ["Root", expr(node.radicand), expr(node.index)] : ["Sqrt", expr(node.radicand)];
    case "scripts": return scripts(node.base, node.sup, node.sub, null);
    case "list": return ["List", ...node.items.map(expr)];
    case "symbol": {
      if (node.name === "infty") return "PositiveInfinity";
      return no(`symbool ${node.name}`);
    }
    case "operator": return no(`losse ${node.op}`);
    case "unknown": return no("onbekend teken");
    case "accent": return no("vector of accent");
    case "matrix": return no("matrix");
  }
}

function variable(name: string): string {
  if (name === "e") return "ExponentialE";
  if (name === "pi") return "Pi";
  return name;
}

const isFunctionId = (x: NotationNode | undefined): boolean =>
  !!x && ((x.kind === "identifier" && LATEX_FUNCTIONS.has(x.name)) ||
    (x.kind === "scripts" && x.base.kind === "identifier" && LATEX_FUNCTIONS.has(x.base.name)));

/** A base with super- and subscripts; `arg` when it is a function applied to an argument. */
function scripts(base: NotationNode, sup: NotationNode | null, sub: NotationNode | null, arg: MathJson | null): MathJson {
  if (base.kind === "identifier" && LATEX_FUNCTIONS.has(base.name)) {
    if (arg === null) return no(`${base.name} zonder argument`);
    const name = base.name;
    const minusOne = sup && sup.kind === "row" && sup.children.length === 2 && sup.children[0]!.kind === "operator" &&
      sup.children[0]!.op === "minus" && sup.children[1]!.kind === "number" && sup.children[1]!.value === "1";
    if (minusOne && INVERSE[name]) return sub ? no("index bij inverse") : [INVERSE[name]!, arg];
    let f: MathJson;
    if (sub) f = name === "log" ? ["Log", arg, expr(sub)] : no(`${name} met index`);
    else f = apply(name, arg);
    return sup ? ["Power", f, expr(sup)] : f;
  }
  if (sup && sup.kind === "symbol" && sup.name === "circ") {
    if (sub) return no("graden met index");
    return ["Degrees", expr(base)];
  }
  if (sup && sup.kind === "symbol" && sup.name === "prime") return no("afgeleide");
  let b: MathJson;
  if (sub) {
    if (base.kind === "identifier" && !LATEX_FUNCTIONS.has(base.name) && (sub.kind === "number" || sub.kind === "identifier"))
      b = `${base.name}_${sub.kind === "number" ? sub.value : sub.name}`;
    else if (base.kind === "symbol" && ["sum", "prod", "int", "lim"].includes(base.name)) return no(base.name);
    else return no("index");
  } else b = expr(base);
  return sup ? ["Power", b, expr(sup)] : b;
}

function apply(name: string, arg: MathJson): MathJson {
  const head = HEAD[name] ?? no(name);
  // max(a, b): the list in the brackets is the arguments
  if (Array.isArray(arg) && (arg[0] === "Tuple" || arg[0] === "List")) return [head, ...arg.slice(1)];
  return [head, arg];
}

/* ------------------------------------------------------------------ rows: relations, sums, products */

type Item = NotationNode;
const opOf = (x: Item | undefined): OperatorName | null => (x && x.kind === "operator" ? x.op : null);

function row(items: readonly Item[]): MathJson {
  if (!items.length) return no("leeg");
  // relations, lowest: a < b < c stays one chain
  const parts: Item[][] = [[]], rels: string[] = [];
  for (const it of items) {
    const op = opOf(it);
    if (op && RELATION[op]) { rels.push(RELATION[op]!); parts.push([]); continue; }
    if (op === "rightarrow" || op === "Rightarrow") return no("pijl");
    parts.at(-1)!.push(it);
  }
  if (!rels.length) return sum(parts[0]!);
  const sides = parts.map(sum);
  if (rels.length === 1) return [rels[0]!, sides[0]!, sides[1]!];
  if (rels.every((r) => r === rels[0])) return [rels[0]!, ...sides];
  return ["And", ...rels.map((r, k): MathJson => [r, sides[k]!, sides[k + 1]!])];
}

/** Terms joined by + and -, with a sign in front allowed. */
function sum(items: readonly Item[]): MathJson {
  if (!items.length) return no("lege kant");
  const terms: MathJson[] = [];
  let i = 0;
  while (i < items.length) {
    let sign = 1;
    while (opOf(items[i]) === "plus" || opOf(items[i]) === "minus" || opOf(items[i]) === "plusminus") {
      if (opOf(items[i]) === "plusminus") return no("±");
      if (opOf(items[i]) === "minus") sign = -sign;
      i++;
    }
    let j = i;
    // a sign right after ×, ·, : or / belongs to the factor (2 · -3), not a new term
    const MULT = ["times", "cdot", "divide", "slash", "colon"];
    while (j < items.length && !(["plus", "minus", "plusminus"].includes(opOf(items[j]) ?? "") && j > i && !MULT.includes(opOf(items[j - 1]) ?? ""))) j++;
    if (j === i) return no("teken zonder getal");
    const t = product(items.slice(i, j));
    terms.push(sign < 0 ? (terms.length ? ["Negate", t] : negate(t)) : t);
    i = j;
  }
  if (terms.length === 1) return terms[0]!;
  // a - b as Subtract when it is just two terms; otherwise Add with Negate
  if (terms.length === 2 && Array.isArray(terms[1]) && terms[1][0] === "Negate") return ["Subtract", terms[0]!, terms[1][1]!];
  return ["Add", ...terms];
}

const negate = (t: MathJson): MathJson => (typeof t === "number" ? -t : ["Negate", t]);

/** Factors joined by ×, ·, *, :, ÷ and /, left to right; adjacent factors multiply first. */
function product(items: readonly Item[]): MathJson {
  const groups: { op: "Multiply" | "Divide" | null; items: Item[] }[] = [{ op: null, items: [] }];
  for (const it of items) {
    const op = opOf(it);
    if (op === "times" || op === "cdot" || (it.kind === "symbol" && it.name === "ast")) { groups.push({ op: "Multiply", items: [] }); continue; }
    if (op === "divide" || op === "slash" || op === "colon") { groups.push({ op: "Divide", items: [] }); continue; }
    groups.at(-1)!.items.push(it);
  }
  let acc: MathJson | null = null;
  for (const g of groups) {
    if (!g.items.length) return no("bewerking zonder getal");
    // a sign right after × or / (2 · -3)
    let v: MathJson;
    if (opOf(g.items[0]) === "minus" || opOf(g.items[0]) === "plus") {
      const rest = implicit(g.items.slice(1));
      v = opOf(g.items[0]) === "minus" ? negate(rest) : rest;
    } else v = implicit(g.items);
    acc = acc === null ? v : g.op === "Divide" ? ["Divide", acc, v] : mul(acc, v);
  }
  return acc!;
}

const mul = (a: MathJson, b: MathJson): MathJson =>
  ["Multiply", ...(Array.isArray(a) && a[0] === "Multiply" ? a.slice(1) : [a]), ...(Array.isArray(b) && b[0] === "Multiply" ? b.slice(1) : [b])] as MathJson;

/** Adjacent factors: 2x, 2(x+1), sin x, f(x), 5!, 20%. */
function implicit(items: readonly Item[]): MathJson {
  const factors: MathJson[] = [];
  let i = 0;
  while (i < items.length) {
    const it = items[i]!;
    const op = opOf(it);
    if (op === "factorial") {
      if (!factors.length) return no("! zonder getal");
      factors.push(["Factorial", factors.pop()!]);
      i++;
      continue;
    }
    if (it.kind === "symbol" && it.name === "%") {
      if (!factors.length) return no("% zonder getal");
      factors.push(["Divide", factors.pop()!, 100]);
      i++;
      continue;
    }
    if (op) return no(`teken ${op}`);
    if (isFunctionId(it)) {
      // the argument: brackets right after it, or the factors up to the next operator or function
      const next = items[i + 1];
      let arg: MathJson, used: number;
      if (next && next.kind === "group" && next.open !== "|") { arg = expr(next); used = 2; }
      else {
        let j = i + 1;
        while (j < items.length && !opOf(items[j]) && !isFunctionId(items[j]) && !(items[j]!.kind === "symbol")) j++;
        if (j === i + 1) return no("functie zonder argument");
        arg = implicit(items.slice(i + 1, j));
        used = j - i;
      }
      factors.push(it.kind === "scripts" ? scripts(it.base, it.sup, it.sub, arg) : apply((it as { name: string }).name, arg));
      i += used;
      continue;
    }
    const next = items[i + 1];
    if (it.kind === "identifier" && FUNCTION_LETTERS.has(it.name) && next && next.kind === "group" && next.open === "(") {
      const a = expr(next);
      factors.push(Array.isArray(a) && a[0] === "Tuple" ? [it.name, ...a.slice(1)] : [it.name, a]);
      i += 2;
      continue;
    }
    // digits written apart ("1 2") are not implicit multiplication of numbers
    if (it.kind === "number" && factors.length && typeof factors.at(-1) === "number") return no("twee getallen naast elkaar");
    factors.push(expr(it));
    i++;
  }
  if (!factors.length) return no("leeg");
  return factors.length === 1 ? factors[0]! : factors.reduce(mul);
}
