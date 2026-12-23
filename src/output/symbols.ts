import type { OperatorName } from "../notation/tree.ts";

interface OperatorSpelling {
  readonly latex: string;
  /** Unicode code point(s), written as numeric character references in MathML. */
  readonly unicode: string;
}

export const OPERATORS: Readonly<Record<OperatorName, OperatorSpelling>> = Object.freeze({
  plus: { latex: "+", unicode: "+" },
  minus: { latex: "-", unicode: "−" },
  plusminus: { latex: "\\pm", unicode: "±" },
  times: { latex: "\\times", unicode: "×" },
  cdot: { latex: "\\cdot", unicode: "⋅" },
  divide: { latex: "\\div", unicode: "÷" },
  slash: { latex: "/", unicode: "/" },
  eq: { latex: "=", unicode: "=" },
  neq: { latex: "\\neq", unicode: "≠" },
  lt: { latex: "<", unicode: "<" },
  gt: { latex: ">", unicode: ">" },
  le: { latex: "\\leq", unicode: "≤" },
  ge: { latex: "\\geq", unicode: "≥" },
  approx: { latex: "\\approx", unicode: "≈" },
  rightarrow: { latex: "\\rightarrow", unicode: "→" },
  Rightarrow: { latex: "\\Rightarrow", unicode: "⇒" },
  factorial: { latex: "!", unicode: "!" },
  colon: { latex: ":", unicode: ":" },
});

/**
 * Unicode for `symbol` nodes. `op: true` renders as <mo> (operators, relations, big
 * operators), otherwise <mi>. Names without an entry render as text in <mi>.
 */
export const SYMBOLS: Readonly<Record<string, { unicode: string; op?: boolean }>> = Object.freeze({
  infty: { unicode: "∞" }, partial: { unicode: "∂" }, nabla: { unicode: "∇" },
  emptyset: { unicode: "∅" }, prime: { unicode: "′", op: true }, circ: { unicode: "∘", op: true },
  angle: { unicode: "∠" }, hbar: { unicode: "ℏ" }, aleph: { unicode: "ℵ" }, "%": { unicode: "%" },
  int: { unicode: "∫", op: true }, iint: { unicode: "∬", op: true }, oint: { unicode: "∮", op: true },
  sum: { unicode: "∑", op: true }, prod: { unicode: "∏", op: true },
  bigcup: { unicode: "⋃", op: true }, bigcap: { unicode: "⋂", op: true },
  in: { unicode: "∈", op: true }, notin: { unicode: "∉", op: true }, ni: { unicode: "∋", op: true },
  subset: { unicode: "⊂", op: true }, subseteq: { unicode: "⊆", op: true },
  supset: { unicode: "⊃", op: true }, supseteq: { unicode: "⊇", op: true },
  cup: { unicode: "∪", op: true }, cap: { unicode: "∩", op: true },
  vee: { unicode: "∨", op: true }, wedge: { unicode: "∧", op: true }, neg: { unicode: "¬", op: true },
  forall: { unicode: "∀", op: true }, exists: { unicode: "∃", op: true },
  equiv: { unicode: "≡", op: true }, sim: { unicode: "∼", op: true }, simeq: { unicode: "≃", op: true },
  cong: { unicode: "≅", op: true }, propto: { unicode: "∝", op: true }, perp: { unicode: "⊥", op: true },
  ll: { unicode: "≪", op: true }, gg: { unicode: "≫", op: true }, mp: { unicode: "∓", op: true },
  leftarrow: { unicode: "←", op: true }, leftrightarrow: { unicode: "↔", op: true },
  Leftrightarrow: { unicode: "⇔", op: true }, iff: { unicode: "⟺", op: true },
  mapsto: { unicode: "↦", op: true }, longrightarrow: { unicode: "⟶", op: true },
  otimes: { unicode: "⊗", op: true }, oplus: { unicode: "⊕", op: true }, ast: { unicode: "∗", op: true },
  langle: { unicode: "⟨", op: true }, rangle: { unicode: "⟩", op: true },
  lfloor: { unicode: "⌊", op: true }, rfloor: { unicode: "⌋", op: true },
  lceil: { unicode: "⌈", op: true }, rceil: { unicode: "⌉", op: true },
  triangle: { unicode: "△" }, ldots: { unicode: "…", op: true }, cdots: { unicode: "⋯", op: true },
  vdots: { unicode: "⋮", op: true }, Vert: { unicode: "‖", op: true },
  "#": { unicode: "#" }, "&": { unicode: "&" }, _: { unicode: "_" }, $: { unicode: "$" }, "?": { unicode: "?" },
  varphi: { unicode: "φ" }, vartheta: { unicode: "ϑ" }, varsigma: { unicode: "ς" }, varpi: { unicode: "ϖ" },
});

export const ACCENTS: Readonly<Record<string, { latex: string; unicode: string; under?: boolean }>> = Object.freeze({
  vec: { latex: "\\vec", unicode: "→" },
  hat: { latex: "\\hat", unicode: "^" },
  tilde: { latex: "\\tilde", unicode: "~" },
  dot: { latex: "\\dot", unicode: "˙" },
  overline: { latex: "\\overline", unicode: "―" },
  underline: { latex: "\\underline", unicode: "―", under: true },
});

export const GREEK: Readonly<Record<string, string>> = Object.freeze({
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε",
  zeta: "ζ", eta: "η", theta: "θ", iota: "ι", kappa: "κ",
  lambda: "λ", mu: "μ", nu: "ν", xi: "ξ", pi: "π",
  rho: "ρ", sigma: "σ", tau: "τ", upsilon: "υ", phi: "φ",
  chi: "χ", psi: "ψ", omega: "ω",
  Gamma: "Γ", Delta: "Δ", Theta: "Θ", Lambda: "Λ", Xi: "Ξ",
  Pi: "Π", Sigma: "Σ", Upsilon: "Υ", Phi: "Φ", Psi: "Ψ", Omega: "Ω",
});

/** Function names with a standard LaTeX command. Others use \operatorname{...}. */
export const LATEX_FUNCTIONS: ReadonlySet<string> = new Set([
  "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
  "sinh", "cosh", "tanh", "coth", "log", "ln", "exp", "lim", "max", "min", "det", "gcd",
]);

export const LATEX_FENCES: Readonly<Record<string, { open: string; close: string }>> = Object.freeze({
  "(": { open: "\\left(", close: "\\right)" },
  ")": { open: "\\left)", close: "\\right)" },
  "[": { open: "\\left[", close: "\\right]" },
  "]": { open: "\\left]", close: "\\right]" },
  "{": { open: "\\left\\{", close: "\\right\\}" },
  "}": { open: "\\left\\}", close: "\\right\\}" },
  "|": { open: "\\left|", close: "\\right|" },
});

/** Numeric character reference for every non-ASCII character and XML specials. */
export function xmlText(text: string): string {
  let out = "";
  for (const ch of text) {
    const code = ch.codePointAt(0)!;
    if (ch === "&") out += "&amp;";
    else if (ch === "<") out += "&lt;";
    else if (ch === ">") out += "&gt;";
    else if (ch === '"') out += "&quot;";
    else if (code > 0x7e) out += `&#x${code.toString(16).toUpperCase()};`;
    else out += ch;
  }
  return out;
}
