import type { NotationNode } from "../notation/tree.ts";
import { PROFILES, type NotationProfile } from "../notation/profiles.ts";
import { ACCENTS, GREEK, OPERATORS, SYMBOLS, xmlText } from "./symbols.ts";
import { isPrescriptLog } from "./latex.ts";

export interface MathMLOptions {
  readonly profile?: NotationProfile;
  /** Render as a display (block) formula. */
  readonly display?: boolean;
  /** Add `data-strokes` attributes with the source stroke IDs (URI-encoded, space-separated). */
  readonly includeSource?: boolean;
}

/**
 * Write a notation tree as MathML Core. Only numeric character references are used,
 * so the output is valid in both HTML and strict XML.
 */
export function toMathML(node: NotationNode, options: MathMLOptions = {}): string {
  const ctx: Ctx = {
    profile: options.profile ?? PROFILES.standard,
    source: options.includeSource === true,
  };
  const display = options.display ? ' display="block"' : "";
  return `<math xmlns="http://www.w3.org/1998/Math/MathML"${display}>${write(node, ctx)}</math>`;
}

interface Ctx {
  readonly profile: NotationProfile;
  readonly source: boolean;
}

function attrs(node: NotationNode, ctx: Ctx): string {
  if (!ctx.source || !node.source || node.source.length === 0) return "";
  return ` data-strokes="${xmlText(node.source.map(encodeURIComponent).join(" "))}"`;
}

function el(tag: string, node: NotationNode, ctx: Ctx, content: string): string {
  return `<${tag}${attrs(node, ctx)}>${content}</${tag}>`;
}

function mo(text: string, extra = ""): string {
  return `<mo${extra}>${xmlText(text)}</mo>`;
}

function write(node: NotationNode, ctx: Ctx): string {
  switch (node.kind) {
    case "number": {
      const text = ctx.profile.decimalSeparator === "," ? node.value.replace(".", ",") : node.value;
      return el("mn", node, ctx, xmlText(text));
    }
    case "identifier": {
      const { name } = node;
      // Single letters render italic, multi-letter names (sin, log) upright: MathML default.
      if (name in GREEK) return el("mi", node, ctx, xmlText(GREEK[name]!));
      return el("mi", node, ctx, xmlText(name));
    }
    case "operator":
      return el("mo", node, ctx, xmlText(OPERATORS[node.op].unicode));
    case "row":
      return el("mrow", node, ctx, node.children.map((c) => write(c, ctx)).join(""));
    case "group": {
      const close = node.close === null ? "" : mo(node.close, ' fence="true"');
      return el("mrow", node, ctx, mo(node.open, ' fence="true"') + write(node.body, ctx) + close);
    }
    case "fraction":
      return el("mfrac", node, ctx, wrap(node.numerator, ctx) + wrap(node.denominator, ctx));
    case "root":
      return node.index
        ? el("mroot", node, ctx, wrap(node.radicand, ctx) + wrap(node.index, ctx))
        : el("msqrt", node, ctx, write(node.radicand, ctx));
    case "scripts": {
      if (isPrescriptLog(node, ctx.profile))
        return el("mmultiscripts", node, ctx, `${write(node.base, ctx)}<mprescripts/><none/>${wrap(node.sub!, ctx)}`);
      const base = wrap(node.base, ctx);
      if (node.sub && node.sup)
        return el("msubsup", node, ctx, base + wrap(node.sub, ctx) + wrap(node.sup, ctx));
      if (node.sub) return el("msub", node, ctx, base + wrap(node.sub, ctx));
      if (node.sup) return el("msup", node, ctx, base + wrap(node.sup, ctx));
      return write(node.base, ctx);
    }
    case "list":
      return el(
        "mrow",
        node,
        ctx,
        node.items
          .map((item, i) => (i === 0 ? "" : mo(ctx.profile.listSeparator, ' separator="true"')) + write(item, ctx))
          .join(""),
      );
    case "unknown":
      return el("merror", node, ctx, "<mtext>?</mtext>");
    case "symbol": {
      const bb = /^mathbb\{([A-Za-z])\}$/.exec(node.name);
      if (bb) return el("mi", node, ctx, xmlText(doubleStruck(bb[1]!)));
      const s = SYMBOLS[node.name];
      if (!s) return el("mi", node, ctx, xmlText(node.name));
      return el(s.op ? "mo" : "mi", node, ctx, xmlText(s.unicode));
    }
    case "accent": {
      const a = ACCENTS[node.accent]!;
      return a.under
        ? el("munder", node, ctx, wrap(node.base, ctx) + mo(a.unicode, ' accentunder="true"'))
        : el("mover", node, ctx, wrap(node.base, ctx) + mo(a.unicode, ' accent="true"'));
    }
    case "matrix":
      return el("mtable", node, ctx, node.rows
        .map((r) => `<mtr>${r.map((c) => `<mtd>${write(c, ctx)}</mtd>`).join("")}</mtr>`).join(""));
  }
}

/** Double-struck capital (ℝ, ℕ, ...): letterlike symbols where Unicode has them. */
function doubleStruck(letter: string): string {
  const special: Record<string, string> = { C: "ℂ", H: "ℍ", N: "ℕ", P: "ℙ", Q: "ℚ", R: "ℝ", Z: "ℤ" };
  if (special[letter]) return special[letter]!;
  const upper = letter.toUpperCase();
  return String.fromCodePoint(0x1d538 + upper.charCodeAt(0) - 65);
}

/** Script and fraction children must be exactly one element: wrap rows explicitly. */
function wrap(node: NotationNode, ctx: Ctx): string {
  const out = write(node, ctx);
  return node.kind === "row" ? out : `<mrow>${out}</mrow>`;
}
