import type { Stroke } from "../contract/ink.ts";
import { fromLatexTokens, type LatexToken } from "../notation/fromLatex.ts";
import type { NotationProfile } from "../notation/profiles.ts";
import { PROFILES } from "../notation/profiles.ts";
import type { NotationNode } from "../notation/tree.ts";
import { assignStrokes as alignStrokes } from "../text/candidates.ts";

/** Tokens that structure LaTeX but are never drawn: they get no source strokes. */
const INVISIBLE = new Set(["{", "}", "^", "_", " ", "&", "\\\\", "\\begin{matrix}", "\\end{matrix}"]);

/**
 * Assign every stroke to one visible token, from the CTC emission frame of every token
 * (candidates.ts assignStrokes: the model fires either at the end or at the start of a symbol,
 * read from this call; a stroke goes to the symbol owning most of its frames). Measured with
 * training/scripts/eval_stroke_alignment.ts (the first version, "the token emitted inside the
 * stroke, else the one before", gave 48% of symbols exactly their strokes).
 *
 * @param tokens      output tokens
 * @param tokenFrames emission frame per token (same length as tokens)
 * @param frameStroke stroke index for every encoder frame
 * @param exclusive   token index -> the exact strokes of a corrected symbol: those strokes go to
 *                    that token, and the token takes no other strokes ("these strokes are X")
 * @returns stroke indices per token (empty for invisible tokens)
 */
export function assignStrokes(tokens: readonly string[], tokenFrames: readonly number[],
                              frameStroke: ArrayLike<number>,
                              exclusive: ReadonlyMap<number, ReadonlySet<number>> = new Map()): number[][] {
  const out: number[][] = tokens.map(() => []);
  const pinned = new Set<number>();
  for (const [k, set] of exclusive) for (const s of set) { pinned.add(s); out[k]!.push(s); }
  const visible = tokens.map((t, k) => (INVISIBLE.has(t) || exclusive.has(k) ? -1 : k)).filter((k) => k >= 0)
    .sort((a, b) => tokenFrames[a]! - tokenFrames[b]!);
  let nStrokes = 0;
  for (let f = 0; f < frameStroke.length; f++) nStrokes = Math.max(nStrokes, frameStroke[f]! + 1);
  if (visible.length) {
    const T = frameStroke.length;
    const sets = alignStrokes(visible.map((k) => [tokenFrames[k]!, tokenFrames[k]!] as [number, number]), T,
      (t) => (pinned.has(frameStroke[t]!) ? [] : [frameStroke[t]!]), nStrokes, undefined, false);
    sets.forEach((set, i) => out[visible[i]!]!.push(...set));
  }
  for (const list of out) list.sort((a, b) => a - b);
  return out;
}

/**
 * The first version (until 2026-11-15), kept to measure against: per stroke the token emitted
 * inside it, else the last one before it, else the first one after it (48% of symbols exactly
 * their strokes, see assignStrokes).
 */
export function assignStrokesV1(tokens: readonly string[], tokenFrames: readonly number[],
                              frameStroke: ArrayLike<number>,
                              exclusive: ReadonlyMap<number, ReadonlySet<number>> = new Map()): number[][] {
  // `exclusive`: token index -> the exact strokes of a corrected symbol. Those strokes go to
  // that token, and the token takes no other strokes ("these strokes are X" defines X).
  const out: number[][] = tokens.map(() => []);
  const pinned = new Map<number, number>();
  for (const [k, set] of exclusive) for (const s of set) pinned.set(s, k);
  const visible = tokens.map((t, k) => (INVISIBLE.has(t) || exclusive.has(k) ? -1 : k)).filter((k) => k >= 0);
  const framesOf = new Map<number, number[]>();
  for (let f = 0; f < frameStroke.length; f++) {
    const s = frameStroke[f]!;
    if (!framesOf.has(s)) framesOf.set(s, []);
    framesOf.get(s)!.push(f);
  }
  for (const [stroke, frames] of framesOf) {
    if (pinned.has(stroke)) { out[pinned.get(stroke)!]!.push(stroke); continue; }
    if (!visible.length) continue;
    const a = Math.min(...frames), b = Math.max(...frames);
    const inside = visible.find((k) => tokenFrames[k]! >= a && tokenFrames[k]! <= b);
    const before = visible.filter((k) => tokenFrames[k]! < a).at(-1);
    const after = visible.find((k) => tokenFrames[k]! > b);
    const owner = inside ?? before ?? after ?? visible[0]!;
    out[owner]!.push(stroke);
  }
  for (const list of out) list.sort((a, b) => a - b);
  return out;
}


/**
 * Build the notation tree for a model's token output, with source stroke IDs on every node.
 * `strokes` are the strokes the features were computed from (frameStroke indexes into them).
 */
export function treeFromPrediction(tokens: readonly string[], tokenFrames: readonly number[],
                                   frameStroke: ArrayLike<number>, strokes: readonly Stroke[],
                                   profile: NotationProfile = PROFILES.standard,
                                   exclusive: ReadonlyMap<number, ReadonlySet<number>> = new Map()): NotationNode {
  const assigned = assignStrokes(tokens, tokenFrames, frameStroke, exclusive);
  const latexTokens: LatexToken[] = tokens.map((token, k) => {
    const ids = assigned[k]!.map((s) => strokes[s]!.id);
    return ids.length ? { token, source: ids } : { token };
  });
  return fromLatexTokens(latexTokens, profile);
}
