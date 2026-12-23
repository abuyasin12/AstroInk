/**
 * The notation tree: what was written, not what it means.
 *
 * - Every node may carry `source`: the IDs of the strokes it was recognized from.
 * - Relations and operators live in a flat `row`, so `1 < x < 2` stays one row
 *   instead of being expanded into separate comparisons.
 * - No simplification happens here: `x + x` stays `x + x`.
 */

export type StrokeIds = readonly string[];

export type OperatorName =
  | "plus"
  | "minus"
  | "plusminus"
  | "times"
  | "cdot"
  | "divide"
  | "slash"
  | "eq"
  | "neq"
  | "lt"
  | "gt"
  | "le"
  | "ge"
  | "approx"
  | "rightarrow"
  | "Rightarrow"
  | "factorial"
  | "colon";

export type Fence = "(" | ")" | "[" | "]" | "{" | "}" | "|";

interface Base {
  readonly source?: StrokeIds;
}

/** A number in canonical form: digits with an optional single "." (e.g. "1.5", ".5"). */
export interface NumberNode extends Base {
  readonly kind: "number";
  readonly value: string;
}

/** A variable, Greek letter name ("alpha", "pi") or function name ("sin", "log"). */
export interface IdentifierNode extends Base {
  readonly kind: "identifier";
  readonly name: string;
}

export interface OperatorNode extends Base {
  readonly kind: "operator";
  readonly op: OperatorName;
}

export interface RowNode extends Base {
  readonly kind: "row";
  readonly children: readonly NotationNode[];
}

/** Fenced content. `close: null` marks a missing closing fence (shown, not invented). */
export interface GroupNode extends Base {
  readonly kind: "group";
  readonly open: Fence;
  readonly close: Fence | null;
  readonly body: NotationNode;
}

export interface FractionNode extends Base {
  readonly kind: "fraction";
  readonly numerator: NotationNode;
  readonly denominator: NotationNode;
}

export interface RootNode extends Base {
  readonly kind: "root";
  readonly radicand: NotationNode;
  readonly index: NotationNode | null;
}

export interface ScriptsNode extends Base {
  readonly kind: "scripts";
  readonly base: NotationNode;
  readonly sup: NotationNode | null;
  readonly sub: NotationNode | null;
}

/** A list or coordinate; the separator is chosen by the notation profile on output. */
export interface ListNode extends Base {
  readonly kind: "list";
  readonly items: readonly NotationNode[];
}

/** Something the recognizer could not interpret. Always visible; never dropped. */
export interface UnknownNode extends Base {
  readonly kind: "unknown";
  readonly hint?: string;
}

/**
 * A written symbol without structure of its own, named by its LaTeX command without the
 * backslash ("infty", "int", "sum", "circ", "prime", "angle", "%"). Big operators keep
 * their limits in a surrounding `scripts` node, exactly as written.
 */
export interface SymbolNode extends Base {
  readonly kind: "symbol";
  readonly name: string;
}

export type AccentName = "vec" | "hat" | "tilde" | "dot" | "overline" | "underline";

/** A mark above or below a base: \vec{v}, \overline{x}. */
export interface AccentNode extends Base {
  readonly kind: "accent";
  readonly accent: AccentName;
  readonly base: NotationNode;
}

/** Rows of cells, e.g. a column vector. Fences are a surrounding `group`. */
export interface MatrixNode extends Base {
  readonly kind: "matrix";
  readonly rows: readonly (readonly NotationNode[])[];
}

export type NotationNode =
  | NumberNode
  | IdentifierNode
  | OperatorNode
  | RowNode
  | GroupNode
  | FractionNode
  | RootNode
  | ScriptsNode
  | ListNode
  | UnknownNode
  | SymbolNode
  | AccentNode
  | MatrixNode;

/** Depth-first visit of every node. */
export function* walk(node: NotationNode): Generator<NotationNode> {
  yield node;
  switch (node.kind) {
    case "row":
      for (const child of node.children) yield* walk(child);
      break;
    case "group":
      yield* walk(node.body);
      break;
    case "fraction":
      yield* walk(node.numerator);
      yield* walk(node.denominator);
      break;
    case "root":
      yield* walk(node.radicand);
      if (node.index) yield* walk(node.index);
      break;
    case "scripts":
      yield* walk(node.base);
      if (node.sup) yield* walk(node.sup);
      if (node.sub) yield* walk(node.sub);
      break;
    case "list":
      for (const item of node.items) yield* walk(item);
      break;
    case "accent":
      yield* walk(node.base);
      break;
    case "matrix":
      for (const row of node.rows) for (const cell of row) yield* walk(cell);
      break;
  }
}

/** True when the tree is incomplete: an unknown node, a missing fence or an empty row. */
export function isIncomplete(node: NotationNode): boolean {
  for (const n of walk(node)) {
    if (n.kind === "unknown") return true;
    if (n.kind === "group" && n.close === null) return true;
    if (n.kind === "row" && n.children.length === 0) return true;
  }
  return false;
}

const NUMBER = /^(?:\d+(?:\.\d*)?|\.\d+)$/;

/** Small constructors that validate their arguments; handy for models and tests. */
export const n = {
  num(value: string, source?: StrokeIds): NumberNode {
    if (!NUMBER.test(value)) throw new RangeError(`Not a canonical number: "${value}"`);
    return { kind: "number", value, ...(source && { source }) };
  },
  id(name: string, source?: StrokeIds): IdentifierNode {
    if (!/^[A-Za-z]+$/.test(name)) throw new RangeError(`Invalid identifier: "${name}"`);
    return { kind: "identifier", name, ...(source && { source }) };
  },
  op(op: OperatorName, source?: StrokeIds): OperatorNode {
    return { kind: "operator", op, ...(source && { source }) };
  },
  row(...children: NotationNode[]): RowNode {
    return { kind: "row", children };
  },
  group(body: NotationNode, open: Fence = "(", close: Fence | null = matching(open)): GroupNode {
    return { kind: "group", open, close, body };
  },
  frac(numerator: NotationNode, denominator: NotationNode, source?: StrokeIds): FractionNode {
    return { kind: "fraction", numerator, denominator, ...(source && { source }) };
  },
  root(radicand: NotationNode, index: NotationNode | null = null, source?: StrokeIds): RootNode {
    return { kind: "root", radicand, index, ...(source && { source }) };
  },
  scripts(base: NotationNode, sup: NotationNode | null, sub: NotationNode | null = null): ScriptsNode {
    return { kind: "scripts", base, sup, sub };
  },
  list(...items: NotationNode[]): ListNode {
    return { kind: "list", items };
  },
  unknown(hint?: string, source?: StrokeIds): UnknownNode {
    return { kind: "unknown", ...(hint !== undefined && { hint }), ...(source && { source }) };
  },
  sym(name: string, source?: StrokeIds): SymbolNode {
    if (!/^(?:[A-Za-z]+|[%#&$_?]|mathbb\{[A-Za-z]\})$/.test(name)) throw new RangeError(`Invalid symbol name: "${name}"`);
    return { kind: "symbol", name, ...(source && { source }) };
  },
  accent(accent: AccentName, base: NotationNode, source?: StrokeIds): AccentNode {
    return { kind: "accent", accent, base, ...(source && { source }) };
  },
  matrix(rows: NotationNode[][]): MatrixNode {
    return { kind: "matrix", rows };
  },
};

function matching(open: Fence): Fence {
  return ({ "(": ")", "[": "]", "{": "}", "|": "|", ")": "(", "]": "[", "}": "{" } as const)[open];
}
