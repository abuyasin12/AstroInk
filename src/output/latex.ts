import type { NotationNode } from "../notation/tree.ts";
import { PROFILES, type NotationProfile } from "../notation/profiles.ts";
import { ACCENTS, GREEK, LATEX_FENCES, LATEX_FUNCTIONS, OPERATORS } from "./symbols.ts";

export interface LatexOptions {
  readonly profile?: NotationProfile;
}

/**
 * Write a notation tree as standard LaTeX (amsmath-compatible; also renders in KaTeX/MathJax).
 * No editor-specific commands are emitted.
 */
export function toLatex(node: NotationNode, options: LatexOptions = {}): string {
  return write(node, options.profile ?? PROFILES.standard);
}

/**
 * Concatenate LaTeX fragments. A control word such as `\Rightarrow` followed by a letter
 * needs a separating space, otherwise `\Rightarrowb` would be an unknown command.
 */
function cat(parts: readonly string[]): string {
  let out = "";
  for (const part of parts) {
    if (part === "") continue;
    if (/\\[A-Za-z]+$/.test(out) && /^[A-Za-z]/.test(part)) out += " ";
    out += part;
  }
  return out;
}

function braced(node: NotationNode, profile: NotationProfile): string {
  return `{${write(node, profile)}}`;
}

function isAtomic(node: NotationNode): boolean {
  return (
    node.kind === "number" ||
    node.kind === "identifier" ||
    node.kind === "group" ||
    node.kind === "unknown"
  );
}

/** log with only a subscript base, written as ²log in profiles with logBase "prescript". */
export function isPrescriptLog(node: NotationNode, profile: NotationProfile): boolean {
  return node.kind === "scripts" && profile.logBase === "prescript" && node.sup === null && node.sub !== null &&
    node.base.kind === "identifier" && node.base.name === "log";
}

function write(node: NotationNode, profile: NotationProfile): string {
  switch (node.kind) {
    case "number":
      return profile.decimalSeparator === "," ? node.value.replace(".", "{,}") : node.value;
    case "identifier": {
      const { name } = node;
      if (name.length === 1) return name;
      if (name in GREEK) return `\\${name}`;
      if (LATEX_FUNCTIONS.has(name)) return `\\${name}`;
      return `\\operatorname{${name}}`;
    }
    case "operator":
      return OPERATORS[node.op].latex;
    case "row":
      return cat(node.children.map((child) => write(child, profile)));
    case "group": {
      const open = LATEX_FENCES[node.open]!.open;
      const close = node.close === null ? "\\right." : LATEX_FENCES[node.close]!.close;
      return cat([open, write(node.body, profile), close]);
    }
    case "fraction":
      return `\\frac${braced(node.numerator, profile)}${braced(node.denominator, profile)}`;
    case "root":
      return node.index
        ? `\\sqrt[${write(node.index, profile)}]${braced(node.radicand, profile)}`
        : `\\sqrt${braced(node.radicand, profile)}`;
    case "scripts": {
      if (isPrescriptLog(node, profile)) return `{}^${braced(node.sub!, profile)}\\log`;
      const base = isAtomic(node.base) ? write(node.base, profile) : braced(node.base, profile);
      const sub = node.sub ? `_${braced(node.sub, profile)}` : "";
      const sup = node.sup ? `^${braced(node.sup, profile)}` : "";
      return `${base}${sub}${sup}`;
    }
    case "list":
      return cat(
        node.items.flatMap((item, i) =>
          i === 0 ? [write(item, profile)] : [profile.listSeparator, write(item, profile)],
        ),
      );
    case "unknown":
      return "\\boxed{?}";
    case "symbol":
      return node.name === "?" ? "?" : `\\${node.name}`;
    case "accent":
      return `${ACCENTS[node.accent]!.latex}${braced(node.base, profile)}`;
    case "matrix":
      return `\\begin{matrix}${node.rows.map((r) => r.map((c) => write(c, profile)).join("&")).join("\\\\")}\\end{matrix}`;
  }
}
