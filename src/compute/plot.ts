import type { MathJson } from "../output/mathjson.ts";

/**
 * Computing with a MathJSON formula (from `toMathJson`), for plotting on the board: `compile` turns it into a
 * function of its variables, `plotOf` says what kind of graph it is. No imports, so it also runs as
 * a browser module (/lib/compute/plot.js).
 */

const CONSTANTS: Readonly<Record<string, number>> = { Pi: Math.PI, ExponentialE: Math.E, PositiveInfinity: Infinity };
const RELATIONS = new Set(["Equal", "NotEqual", "Less", "Greater", "LessEqual", "GreaterEqual", "Approx"]);
/** Function letters: in `f(x) = ...` f is a name, not a variable. */
const FUNCTION_LETTERS = new Set(["f", "g", "h"]);

/** The variables in a formula (not constants, not function names), in order of appearance. */
export function freeVariables(e: MathJson): string[] {
  const out: string[] = [];
  const go = (x: MathJson) => {
    if (typeof x === "string") { if (!(x in CONSTANTS) && !out.includes(x)) out.push(x); return; }
    if (typeof x === "number") return;
    x.slice(1).forEach((a) => go(a as MathJson));
  };
  go(e);
  return out;
}

/** The formula as a function of its variables; NaN where it is undefined (√-1, 1/0 gives ±Infinity). Throws for
 *  what it cannot compute (a relation, an unknown head). */
export function compile(e: MathJson): (vars: Readonly<Record<string, number>>) => number {
  const f = build(e);
  return (vars) => f(vars);
}

type Fn = (v: Readonly<Record<string, number>>) => number;

function build(e: MathJson): Fn {
  if (typeof e === "number") return () => e;
  if (typeof e === "string") {
    if (e in CONSTANTS) { const c = CONSTANTS[e]!; return () => c; }
    return (v) => v[e] ?? NaN;
  }
  const [head, ...rest] = e;
  const a = rest.map((x) => build(x as MathJson));
  const one = (g: (x: number) => number): Fn => { const f = a[0]!; return (v) => g(f(v)); };
  switch (head) {
    case "Add": return (v) => a.reduce((s, f) => s + f(v), 0);
    case "Subtract": return (v) => a[0]!(v) - a[1]!(v);
    case "Negate": return one((x) => -x);
    case "Multiply": return (v) => a.reduce((s, f) => s * f(v), 1);
    case "Divide": return (v) => a[0]!(v) / a[1]!(v);
    case "Power": return (v) => power(a[0]!(v), a[1]!(v));
    case "Sqrt": return one(Math.sqrt);
    case "Root": return (v) => root(a[0]!(v), a[1]!(v));
    case "Abs": return one(Math.abs);
    case "Sin": return one(Math.sin);
    case "Cos": return one(Math.cos);
    case "Tan": return one(Math.tan);
    case "Cot": return one((x) => 1 / Math.tan(x));
    case "Sec": return one((x) => 1 / Math.cos(x));
    case "Csc": return one((x) => 1 / Math.sin(x));
    case "Arcsin": return one(Math.asin);
    case "Arccos": return one(Math.acos);
    case "Arctan": return one(Math.atan);
    case "Sinh": return one(Math.sinh);
    case "Cosh": return one(Math.cosh);
    case "Tanh": return one(Math.tanh);
    case "Coth": return one((x) => 1 / Math.tanh(x));
    case "Ln": return one(Math.log);
    case "Exp": return one(Math.exp);
    case "Log": return a.length > 1 ? (v) => Math.log(a[0]!(v)) / Math.log(a[1]!(v)) : one(Math.log10);
    case "Degrees": return one((x) => (x * Math.PI) / 180);
    case "Factorial": return one(factorial);
    case "Max": return (v) => Math.max(...a.map((f) => f(v)));
    case "Min": return (v) => Math.min(...a.map((f) => f(v)));
  }
  throw new Error(`Kan niet rekenen met ${head}`);
}

/** x^y, also a negative x with an odd root as exponent (x^(1/3)). */
function power(x: number, y: number): number {
  const r = Math.pow(x, y);
  if (!Number.isNaN(r) || x >= 0) return r;
  const q = 1 / y, k = Math.round(q);
  return Math.abs(q - k) < 1e-9 && k % 2 !== 0 ? -Math.pow(-x, y) : NaN;
}
function root(x: number, n: number): number {
  if (x >= 0) return Math.pow(x, 1 / n);
  return Number.isInteger(n) && n % 2 !== 0 ? -Math.pow(-x, 1 / n) : NaN;
}
function factorial(x: number): number {
  if (!Number.isInteger(x) || x < 0) return NaN;
  let r = 1;
  for (let k = 2; k <= x; k++) r *= k;
  return r;
}

/* ------------------------------------------------------------------ what to plot */

/**
 * - `function`: y = f(variable): `y = 2x + 1`, `f(x) = x²`, or just `x² - 1`.
 * - `implicit`: the curve where `zero` = 0, in x and y: `x² + y² = 25`, `x = 3`.
 * - `region`: where `zero` relation 0 holds, in x and y: `y < 2x + 1`; `relation` is Less, LessEqual, Greater
 *   or GreaterEqual.
 * - `equation`: an equation in one variable, `x² = 4`: plot `left` and `right`, the answers are where they meet.
 * `parameters`: the other letters (a, b, ...): sliders on the board.
 */
export type Plot =
  | { readonly kind: "function"; readonly variable: string; readonly expr: MathJson; readonly name?: string; readonly parameters: readonly string[] }
  | { readonly kind: "implicit"; readonly zero: MathJson; readonly parameters: readonly string[] }
  | { readonly kind: "region"; readonly zero: MathJson; readonly relation: "Less" | "LessEqual" | "Greater" | "GreaterEqual"; readonly parameters: readonly string[] }
  | { readonly kind: "equation"; readonly variable: string; readonly left: MathJson; readonly right: MathJson; readonly parameters: readonly string[] };

const has = (e: MathJson, v: string) => freeVariables(e).includes(v);
const params = (e: MathJson, ...not: string[]) => freeVariables(e).filter((v) => !not.includes(v) && !FUNCTION_LETTERS.has(v));
/** The variable along the horizontal axis: x, or t, or else the only letter. */
const along = (vars: readonly string[]): string | null =>
  vars.includes("x") ? "x" : vars.includes("t") ? "t" : vars.length === 1 ? vars[0]! : null;

/** What kind of graph a formula gives; null when it gives none (no variable, ±, a chain of relations, ...). */
export function plotOf(e: MathJson | null): Plot | null {
  if (e === null) return null;
  try { compileCheck(e); } catch { return null; }
  if (Array.isArray(e) && RELATIONS.has(e[0])) {
    if (e.length !== 3) return null;
    const [rel, l, r] = e as unknown as [string, MathJson, MathJson];
    if (rel === "NotEqual" || rel === "Approx") return null;
    // f(x) = ... and y = ... (either side)
    for (const [a, b] of [[l, r], [r, l]] as const) {
      if (rel === "Equal" && Array.isArray(a) && FUNCTION_LETTERS.has(a[0]) && a.length === 2 && typeof a[1] === "string" && !has(b, a[0])) {
        const variable = a[1];
        return { kind: "function", variable, expr: b, name: a[0], parameters: params(b, variable) };
      }
      if (rel === "Equal" && a === "y" && !has(b, "y")) {
        const variable = along(freeVariables(b)) ?? "x";
        return { kind: "function", variable, expr: b, name: "y", parameters: params(b, variable) };
      }
    }
    const zero: MathJson = r === 0 ? l : ["Subtract", l, r];
    const vars = freeVariables(zero).filter((v) => !FUNCTION_LETTERS.has(v));
    if (!vars.length) return null;
    if (rel !== "Equal") return { kind: "region", zero, relation: rel as "Less", parameters: params(zero, "x", "y") };
    // x = 3: a vertical line
    const lone = (a: MathJson, b: MathJson) => typeof a === "string" && a === "x" && !has(b, "x");
    const variable = vars.includes("y") || lone(l, r) || lone(r, l) ? null : along(vars);
    if (!variable) return { kind: "implicit", zero, parameters: params(zero, "x", "y") };
    return { kind: "equation", variable, left: l, right: r, parameters: params(zero, variable) };
  }
  const vars = freeVariables(e).filter((v) => !FUNCTION_LETTERS.has(v));
  const variable = vars.includes("y") ? null : along(vars); // x·y alone is no graph in the plane
  if (!variable) return null;
  return { kind: "function", variable, expr: e, parameters: params(e, variable) };
}

/** Throws when a part of the formula cannot be computed (relations are allowed at the top only). */
function compileCheck(e: MathJson): void {
  if (Array.isArray(e) && RELATIONS.has(e[0])) { for (const x of e.slice(1) as MathJson[]) compileCheck(x); return; }
  if (Array.isArray(e) && FUNCTION_LETTERS.has(e[0])) return; // f(x) on one side of a definition
  build(e);
}
