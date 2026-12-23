import type { NotationProfile } from "./profiles.ts";
import { PROFILES } from "./profiles.ts";
import { n, type AccentName, type Fence, type NotationNode, type OperatorName, type StrokeIds } from "./tree.ts";
import { GREEK, LATEX_FUNCTIONS } from "../output/symbols.ts";

/**
 * Turn a recognizer's LaTeX token sequence (MathWriting normalisation) into a notation tree.
 *
 * - Every token may carry the stroke IDs it was recognized from (e.g. from a CTC forced
 *   alignment); nodes get the strokes of their own tokens as `source`.
 * - The notation profile decides how separators are read: in `nl`, "1,5" is one number and
 *   ";" separates list items; in `standard`, "1.5" is a number and "," separates items.
 * - Nothing is interpreted beyond structure: `x+x` stays `x+x`. Tokens that cannot be
 *   placed become visible `unknown` nodes, never dropped.
 */
export interface LatexToken {
  readonly token: string;
  readonly source?: StrokeIds;
}

const COMMAND = /\\(?:mathbb\{[a-zA-Z]\}|begin\{[a-z]+\}|end\{[a-z]+\}|operatorname\*|[a-zA-Z]+|.)/y;

/** Same tokenisation as the MathWriting evaluation (training/asterink_ml/tokens.py). */
export function tokenizeLatex(s: string): string[] {
  const out: string[] = [];
  let i = 0;
  while (i < s.length) {
    if (s[i] === "\\") {
      COMMAND.lastIndex = i;
      const m = COMMAND.exec(s);
      const tok = m ? m[0] : "\\";
      out.push(tok);
      i += tok.length;
    } else {
      const cp = s.codePointAt(i)!;
      const ch = String.fromCodePoint(cp);
      out.push(ch);
      i += ch.length;
    }
  }
  return out;
}

const OPS: Readonly<Record<string, OperatorName>> = {
  "+": "plus", "-": "minus", "\\pm": "plusminus", "\\times": "times", "\\cdot": "cdot",
  "\\div": "divide", "/": "slash", "=": "eq", "\\ne": "neq", "\\neq": "neq", "<": "lt", ">": "gt",
  "\\le": "le", "\\leq": "le", "\\ge": "ge", "\\geq": "ge", "\\approx": "approx",
  "\\rightarrow": "rightarrow", "\\to": "rightarrow", "\\Rightarrow": "Rightarrow", "!": "factorial", ":": "colon",
};
const OPEN: Readonly<Record<string, Fence>> = { "(": "(", "[": "[", "\\{": "{", "|": "|" };
const CLOSE: Readonly<Record<string, Fence>> = { ")": ")", "]": "]", "\\}": "}", "|": "|" };
const ACCENT: Readonly<Record<string, AccentName>> = {
  "\\vec": "vec", "\\hat": "hat", "\\tilde": "tilde", "\\dot": "dot", "\\overline": "overline", "\\underline": "underline",
};
const FUNCTIONS = [...LATEX_FUNCTIONS].sort((a, b) => b.length - a.length);

export function fromLatexTokens(tokens: readonly (LatexToken | string)[],
                                profile: NotationProfile = PROFILES.standard): NotationNode {
  // \left and \right only size the fence after them (as toLatex writes them); "\right." is no fence at all
  const toks: LatexToken[] = tokens
    .map((t) => (typeof t === "string" ? { token: t } : t))
    .filter((t, k, all) => t.token !== " " && t.token !== "\\left" && t.token !== "\\right" &&
      !(t.token === "." && all[k - 1]?.token === "\\right"));
  const p = new Parser(toks, profile);
  const parts: NotationNode[] = [p.row(new Set())];
  while (p.i < toks.length) {  // an unmatched closer at top level: keep it visible, continue
    const t = toks[p.i++]!;
    parts.push(n.unknown(t.token, t.source), p.row(new Set()));
  }
  const kept = parts.filter((x) => !(x.kind === "row" && x.children.length === 0));
  return kept.length === 1 ? kept[0]! : n.row(...kept);
}

export function fromLatex(latex: string, profile: NotationProfile = PROFILES.standard): NotationNode {
  return fromLatexTokens(tokenizeLatex(latex), profile);
}

class Parser {
  i = 0;
  private readonly t: readonly LatexToken[];
  private readonly profile: NotationProfile;
  constructor(t: readonly LatexToken[], profile: NotationProfile) {
    this.t = t;
    this.profile = profile;
  }

  private peek(k = 0): string | undefined {
    return this.t[this.i + k]?.token;
  }

  private src(...toks: (LatexToken | undefined)[]): StrokeIds | undefined {
    const ids = toks.flatMap((t) => (t?.source ? [...t.source] : []));
    return ids.length ? ids : undefined;
  }

  /** A sequence up to (not including) a stop token; splits on the profile's list separator. */
  row(stop: ReadonlySet<string>, fenced = false): NotationNode {
    const items: NotationNode[][] = [[]];
    while (this.i < this.t.length) {
      const tok = this.peek()!;
      if (stop.has(tok)) break;
      if (CLOSE[tok] && !OPEN[tok]) break;
      if (tok === "|" && fenced && stop.has("|")) break;
      if (tok === this.profile.listSeparator) {
        this.i++;
        items.push([]);
        continue;
      }
      const atom = this.atom();
      if (atom) this.scripts(atom, items.at(-1)!);
    }
    const rows = items.map((r) => (r.length === 1 ? r[0]! : n.row(...r)));
    return rows.length > 1 ? n.list(...rows) : rows[0]!;
  }

  /** Attach ^ and _ (in any order) to the last item of `into`. */
  private scripts(atom: NotationNode, into: NotationNode[]): void {
    into.push(atom);
    while (this.peek() === "^" || this.peek() === "_") {
      const kind = this.t[this.i++]!.token;
      const arg = this.arg();
      const base = into.pop()!;
      if (base.kind === "scripts" && (kind === "^" ? base.sup === null : base.sub === null)) {
        into.push(n.scripts(base.base, kind === "^" ? arg : base.sup, kind === "_" ? arg : base.sub));
      } else {
        into.push(kind === "^" ? n.scripts(base, arg, null) : n.scripts(base, null, arg));
      }
    }
  }

  /** One argument: a braced row or a single atom. */
  private arg(): NotationNode {
    if (this.i >= this.t.length) return n.unknown("missing argument");
    if (this.peek() === "{") {
      this.i++;
      const r = this.row(new Set(["}"]));
      if (this.peek() === "}") this.i++;
      return r;
    }
    return this.atom() ?? n.unknown("missing argument");
  }

  private atom(): NotationNode | null {
    const t = this.t[this.i]!;
    const tok = t.token;
    // Dutch logarithm notation ^{b}log(x) or {}^{b}\log(x): canonical tree is log with subscript b.
    if (tok === "{" && this.peek(1) === "}" && this.peek(2) === "^") {
      this.i += 2;
      if (this.prescriptLogLength() === 0) return n.row();
    }
    const logLen = this.peek() === "^" ? this.prescriptLogLength() : 0;
    if (logLen > 0) {
      this.i++;
      const base = this.arg();
      const l = this.t.slice(this.i, this.i + logLen);
      this.i += logLen;
      return n.scripts(n.id("log", this.src(...l)), null, base);
    }
    if (tok === "^" || tok === "_") {  // script without a base: keep it, with an empty base
      return n.row();
    }
    this.i++;
    if (/^[0-9]$/.test(tok)) return this.number(t);
    if (tok === "{") {
      const r = this.row(new Set(["}"]));
      if (this.peek() === "}") this.i++;
      return r;
    }
    if (/^[A-Za-z]$/.test(tok)) return this.letters(t);
    if (OPS[tok]) return n.op(OPS[tok]!, this.src(t));
    if (OPEN[tok]) return this.group(t);
    if (tok === "\\frac") {
      const num = this.arg();
      const den = this.arg();
      return n.frac(num, den, this.src(t));
    }
    if (tok === "\\sqrt") {
      let index: NotationNode | null = null;
      if (this.peek() === "[") {
        this.i++;
        index = this.row(new Set(["]"]));
        if (this.peek() === "]") this.i++;
      }
      return n.root(this.arg(), index, this.src(t));
    }
    if (ACCENT[tok]) return n.accent(ACCENT[tok]!, this.arg(), this.src(t));
    if (tok === "\\begin{matrix}") return this.matrix();
    if (tok === "\\%") return n.sym("%", this.src(t));
    if (tok === "*") return n.sym("ast", this.src(t));
    if (tok === "\\|") return n.sym("Vert", this.src(t));
    if (tok === "?" || tok === "\\#" || tok === "\\&" || tok === "\\_" || tok === "\\$")
      return n.sym(tok.replace("\\", ""), this.src(t));
    if (tok.startsWith("\\mathbb{")) return n.sym(tok.slice(1), this.src(t));
    const name = tok.slice(1);
    if (tok.startsWith("\\") && (name in GREEK || LATEX_FUNCTIONS.has(name))) return n.id(name, this.src(t));
    if (/^\\[A-Za-z]+$/.test(tok)) return n.sym(name, this.src(t));
    if (tok === "." || tok === ",") return this.number(t, true);
    return n.unknown(tok, this.src(t));
  }

  /** At "^": number of tokens spelling "log" right after the script argument (3, 1 or 0). */
  private prescriptLogLength(): number {
    let k = 1;
    if (this.peek(1) === "{") {
      let depth = 0;
      for (k = 1; this.peek(k) !== undefined; k++) {
        if (this.peek(k) === "{") depth++;
        if (this.peek(k) === "}" && --depth === 0) break;
      }
    }
    if (this.peek(k + 1) === "\\log") return 1;
    return this.peek(k + 1) === "l" && this.peek(k + 2) === "o" && this.peek(k + 3) === "g" ? 3 : 0;
  }

  /** Digits with at most one decimal separator of the active profile. */
  private number(first: LatexToken, startsWithSeparator = false): NotationNode {
    const dec = this.profile.decimalSeparator;
    const parts: LatexToken[] = [first];
    let text = startsWithSeparator ? "" : first.token;
    let seenDot = false;
    if (startsWithSeparator) {
      if (first.token !== dec || !/^[0-9]$/.test(this.peek() ?? "")) return n.unknown(first.token, this.src(first));
      text = ".";
      seenDot = true;
    }
    while (this.i < this.t.length) {
      const tok = this.peek()!;
      if (/^[0-9]$/.test(tok)) { text += tok; parts.push(this.t[this.i++]!); continue; }
      if (tok === dec && !seenDot && /^[0-9]$/.test(this.peek(1) ?? "")) {
        text += "."; seenDot = true; parts.push(this.t[this.i++]!); continue;
      }
      break;
    }
    return n.num(text, this.src(...parts));
  }

  /** Single letters, merging known function names (sin, log, lim, ...). */
  private letters(first: LatexToken): NotationNode {
    this.i--;
    for (const f of FUNCTIONS) {
      const seq = this.t.slice(this.i, this.i + f.length);
      if (seq.length === f.length && seq.map((x) => x.token).join("") === f) {
        this.i += f.length;
        return n.id(f, this.src(...seq));
      }
    }
    this.i++;
    return n.id(first.token, this.src(first));
  }

  private group(open: LatexToken): NotationNode {
    const fence = OPEN[open.token]!;
    const stop = new Set(fence === "|" ? ["|"] : [")", "]", "\\}"]);
    const body = this.row(stop, fence === "|");
    const closeTok = this.t[this.i];
    if (closeTok && CLOSE[closeTok.token]) {
      this.i++;
      const g = n.group(body, fence, CLOSE[closeTok.token]!);
      const s = this.src(open, closeTok);
      return s ? { ...g, source: s } : g;
    }
    const g = n.group(body, fence, null);
    const s = this.src(open);
    return s ? { ...g, source: s } : g;
  }

  private matrix(): NotationNode {
    const rows: NotationNode[][] = [[]];
    const stop = new Set(["&", "\\\\", "\\end{matrix}"]);
    while (this.i < this.t.length) {
      rows.at(-1)!.push(this.row(stop));
      const tok = this.peek();
      this.i++;
      if (tok === "&") continue;
      if (tok === "\\\\") { rows.push([]); continue; }
      break;
    }
    return n.matrix(rows);
  }
}
