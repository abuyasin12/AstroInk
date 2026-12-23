import type { Plot } from "../compute/plot.ts";
import type { MathJson } from "../output/mathjson.ts";
import { visualOrder } from "./ctcLm.ts";

/**
 * Candidates with match percentages for recognized text (2026-11-14):
 * - per character: the top-k characters at the frames where the character was read, with
 *   probabilities (the model's per-frame distribution without the CTC blank, averaged over the
 *   character's frames, sharpened or flattened by a calibrated temperature);
 * - per word and per line: alternatives from the final beam (n-best) with probabilities (softmax
 *   of the beam scores at a calibrated temperature). The beam is often very sure of a word; when it
 *   gives fewer than topK words, the word list is filled with spellings that change one character
 *   to one of its candidates (P(variant) / P(word) = p(alt) / p(char)), all renormalised together.
 * "calibrated" is true only when the temperatures were fitted on held-out data
 * (training/scripts/calibrate_text.ts); otherwise the percentages are the model's raw beliefs.
 */

/**
 * How strokes are given to characters:
 * - "regions": a character's region runs from halfway after the previous character's CTC spike to
 *   halfway before the next one; every stroke with a frame in it (the first version);
 * - "strokes": see assignStrokes.
 */
export type StrokeAlignment = "regions" | "strokes";

export interface Calibration {
  /** Temperature for character distributions (p ~ exp(logp / charT)). */
  readonly charT: number;
  /** Temperature for the n-best softmax (lines and words). */
  readonly seqT: number;
  readonly calibrated: boolean;
}
export const UNCALIBRATED: Calibration = { charT: 1, seqT: 1, calibrated: false };

export interface Candidate {
  readonly text: string;
  readonly p: number;
  /** "letters": a word made by changing one character to one of its candidates (not from the beam). */
  readonly via?: "letters";
  /** A formula reading (script math) as MathML. */
  readonly mathml?: string;
  /** A formula reading as a computable formula (MathJSON), and what graph it gives. */
  readonly mathjson?: MathJson | null;
  readonly plot?: Plot | null;
}
export interface CharResult {
  readonly char: string;
  readonly p: number;
  readonly alternatives: readonly Candidate[];
  /** Ids of the strokes the character was read from. */
  readonly strokeIds: readonly string[];
  /** The character's own ink as pieces of strokes (joined-up writing: part of a stroke). */
  readonly ink?: readonly InkPiece[];
}
export interface WordResult {
  readonly text: string;
  readonly p: number;
  readonly alternatives: readonly Candidate[];
  readonly chars: readonly CharResult[];
}
export interface TextCandidates {
  readonly text: string;
  /** Probability of the whole line (best reading). */
  readonly confidence: number;
  readonly calibrated: boolean;
  readonly lines: readonly Candidate[];
  readonly words: readonly WordResult[];
}

const NEG = -Infinity;

/** Viterbi alignment of `tokens` to the CTC matrix: per token its frames [first, last] ([] if impossible). */
export function ctcSpans(logp: Float32Array, T: number, V: number, tokens: readonly number[], blank = 0): [number, number][] {
  if (!tokens.length || !T) return [];
  const ext = [blank];
  for (const t of tokens) ext.push(t, blank);
  const S = ext.length;
  const dp = new Float64Array(T * S).fill(NEG);
  const bp = new Int32Array(T * S);
  dp[0] = logp[blank]!;
  dp[1] = logp[ext[1]!]!;
  for (let t = 1; t < T; t++) {
    for (let s = 0; s < S; s++) {
      let v = dp[(t - 1) * S + s]!, arg = s;
      if (s >= 1 && dp[(t - 1) * S + s - 1]! > v) { v = dp[(t - 1) * S + s - 1]!; arg = s - 1; }
      if (s >= 2 && ext[s] !== blank && ext[s] !== ext[s - 2] && dp[(t - 1) * S + s - 2]! > v) {
        v = dp[(t - 1) * S + s - 2]!; arg = s - 2;
      }
      dp[t * S + s] = v + logp[t * V + ext[s]!]!;
      bp[t * S + s] = arg;
    }
  }
  let s = dp[(T - 1) * S + S - 1]! >= dp[(T - 1) * S + S - 2]! ? S - 1 : S - 2;
  if (!(dp[(T - 1) * S + s]! > NEG / 2)) return [];
  const spans: [number, number][] = tokens.map(() => [-1, -1]);
  for (let t = T - 1; t >= 0; t--) {
    if (s % 2 === 1) {
      const k = (s - 1) / 2;
      const sp = spans[k]!;
      if (sp[1] < 0) sp[1] = t;
      sp[0] = t;
    }
    if (t > 0) s = bp[t * S + s]!;
  }
  return spans;
}

/** Top-k characters over a frame span (blank excluded), with probabilities. */
export function charDistribution(logp: Float32Array, V: number, itos: readonly string[], span: [number, number],
                                 charT = 1, topK = 5, minP = 0.01): Candidate[] {
  const acc = new Float64Array(V);
  for (let t = span[0]; t <= span[1]; t++) {
    let z = 0;
    const row = new Float64Array(V);
    for (let v = 1; v < V; v++) {
      if ([...itos[v]!].length !== 1) continue;
      row[v] = Math.exp(logp[t * V + v]! / charT);
      z += row[v]!;
    }
    if (z > 0) for (let v = 1; v < V; v++) acc[v] = acc[v]! + row[v]! / z;
  }
  const n = span[1] - span[0] + 1;
  const out: Candidate[] = [];
  for (let v = 1; v < V; v++) if (acc[v]! / n >= minP) out.push({ text: itos[v]!, p: acc[v]! / n });
  return out.sort((a, b) => b.p - a.p).slice(0, topK);
}

function softmax(scores: readonly number[], T: number): number[] {
  const m = Math.max(...scores);
  const e = scores.map((s) => Math.exp((s - m) / T));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}

/** Index permutation that visualOrder applies (reversed digit/Latin runs), so per-character data follows the text. */
function visualPermutation(s: string): number[] {
  const chars = [...s];
  const idx = chars.map((_, i) => i);
  const re = /[0-9٠-٩۰-۹A-Za-z]+/g;
  let m: RegExpExecArray | null;
  const str = chars.join("");
  while ((m = re.exec(str))) {
    const a = [...str.slice(0, m.index)].length, b = a + [...m[0]].length;
    const rev = idx.slice(a, b).reverse();
    for (let i = a; i < b; i++) idx[i] = rev[i - a]!;
  }
  return idx;
}

export interface CandidateInput {
  readonly logp: Float32Array;
  readonly T: number;
  readonly V: number;
  readonly itos: readonly string[];
  /** Final beam (CTC order), best first. */
  readonly nbest: readonly { text: string; score: number }[];
  readonly rtl?: boolean;
  /** Ids of the input strokes (index = stroke number in frameStrokes). */
  readonly strokeIds?: readonly string[];
  /** The strokes (numbers) a model frame reads (model-specific mapping). */
  readonly frameStrokes?: (t: number) => readonly number[];
  readonly alignment?: StrokeAlignment;
  /** Where the model fires inside a character, as a share of the gap to the neighbour (0: at the edge). */
  readonly spikeLead?: number;
  /** Per stroke the (fractional) frame of every point, for the ink pieces per character. */
  readonly pointFrames?: (s: number) => ArrayLike<number>;
  /** Frames follow the writing (ink models, default) rather than image columns (line models). */
  readonly framesInTime?: boolean;
  /** Horizontal extent of every stroke (ink models), to place delayed strokes; line models need none. */
  readonly strokeBoxes?: readonly StrokeBox[];
  readonly calibration?: Calibration;
  readonly topK?: number;
  readonly minP?: number;
}

export function textCandidates(o: CandidateInput): TextCandidates {
  const cal = o.calibration ?? UNCALIBRATED;
  const topK = o.topK ?? 5, minP = o.minP ?? 0.01;
  const show = (s: string) => (o.rtl ? visualOrder(s) : s);
  if (!o.nbest.length) return { text: "", confidence: 0, calibrated: cal.calibrated, lines: [], words: [] };
  const probs = softmax(o.nbest.map((h) => h.score), cal.seqT);
  // merge hypotheses that display identically
  const lineMap = new Map<string, number>();
  o.nbest.forEach((h, i) => lineMap.set(show(h.text), (lineMap.get(show(h.text)) ?? 0) + probs[i]!));
  const lines = [...lineMap.entries()].map(([text, p]) => ({ text, p })).sort((a, b) => b.p - a.p);
  const best = o.nbest[0]!.text;
  const display = show(best);

  // characters (CTC order) -> per-character distributions and strokes
  const stoi = new Map(o.itos.map((c, i) => [c, i] as const));
  const ctcChars = [...best];
  const spans = ctcSpans(o.logp, o.T, o.V, ctcChars.map((c) => stoi.get(c) ?? 0));
  const regions: [number, number][] = spans.map(([a, b], i) => [
    i === 0 ? 0 : Math.floor((spans[i - 1]![1] + a) / 2) + 1,
    i === spans.length - 1 ? o.T - 1 : Math.floor((b + spans[i + 1]![0]) / 2),
  ]);
  const strokeSets = spans.length && o.frameStrokes && o.strokeIds
    ? (o.alignment === "regions" ? regionStrokes(regions, o.frameStrokes) : assignStrokes(spans, o.T, o.frameStrokes, o.strokeIds.length, o.strokeBoxes, true, o.framesInTime ?? true))
        .map((set) => set.map((k) => o.strokeIds![k]!))
    : [];
  const pieces = spans.length && o.frameStrokes && o.strokeIds && o.pointFrames && o.alignment !== "regions"
    ? inkPieces(spans, o.T, o.frameStrokes, o.strokeIds, o.pointFrames, o.strokeBoxes, o.framesInTime ?? true, o.spikeLead ?? 0)
    : null;
  const perChar: CharResult[] = ctcChars.map((c, i) => {
    const span = spans[i] ?? [0, 0];
    const dist = spans.length ? charDistribution(o.logp, o.V, o.itos, span, cal.charT, topK, 0) : [];
    const own = dist.find((d) => d.text === c)?.p ?? 0;
    return {
      char: c, p: own,
      alternatives: dist.filter((d) => d.text !== c && d.p >= minP).slice(0, topK - 1),
      strokeIds: strokeSets[i] ?? [],
      ...(pieces ? { ink: pieces[i] ?? [] } : {}),
    };
  });
  const perm = o.rtl ? visualPermutation(best) : ctcChars.map((_, i) => i);
  const displayChars = perm.map((i) => perChar[i]!);

  // words: split the display text; alternatives from hypotheses with the same number of words
  const words = display.split(" ");
  const byWords = o.nbest.map((h, i) => ({ w: show(h.text).split(" "), p: probs[i]! })).filter((h) => h.w.length === words.length);
  const zw = byWords.reduce((a, h) => a + h.p, 0) || 1;
  const result: WordResult[] = [];
  let pos = 0;
  words.forEach((w, j) => {
    const counts = new Map<string, number>();
    for (const h of byWords) counts.set(h.w[j]!, (counts.get(h.w[j]!) ?? 0) + h.p / zw);
    const n = [...w].length;
    const chars = displayChars.slice(pos, pos + n);
    pos += n + 1; // + the space
    let wp = counts.get(w) ?? 0;
    let alts: Candidate[] = [...counts.entries()].filter(([t, p]) => t !== w && p >= minP).sort((a, b) => b[1] - a[1])
      .slice(0, topK - 1).map(([text, p]) => ({ text, p }));
    if (alts.length < topK - 1 && wp > 0 && chars.map((c) => c.char).join("") === w) {
      const seen = new Set([w, ...alts.map((a) => a.text)]);
      const variants: Candidate[] = [];
      chars.forEach((c, i) => {
        for (const a of c.alternatives) {
          const text = chars.map((d, k) => (k === i ? a.text : d.char)).join("");
          if (!seen.has(text) && c.p > 0) { seen.add(text); variants.push({ text, p: wp * a.p / c.p, via: "letters" }); }
        }
      });
      variants.sort((a, b) => b.p - a.p);
      const all = [...alts, ...variants.slice(0, topK - 1 - alts.length)];
      const z = Math.max(1, wp + all.reduce((t, a) => t + a.p, 0));
      wp /= z;
      alts = all.map((a) => ({ ...a, p: a.p / z })).filter((a) => a.p >= minP);
    }
    if (w) result.push({ text: w, p: wp, alternatives: alts, chars });
  });
  return { text: display, confidence: lines.find((l) => l.text === display)?.p ?? probs[0]!, calibrated: cal.calibrated,
    lines: lines.filter((l) => l.p >= minP).slice(0, topK), words: result };
}

/** "regions": every stroke with a frame in the character's region. */
export function regionStrokes(regions: readonly [number, number][], frameStrokes: (t: number) => readonly number[]): number[][] {
  return regions.map(([a, b]) => {
    const set = new Set<number>();
    for (let t = a; t <= b; t++) for (const k of frameStrokes(t)) set.add(k);
    return [...set].sort((x, y) => x - y);
  });
}

/**
 * "strokes": every stroke goes to one character (two or more only when one stroke clearly holds
 * several letters, as in joined-up writing). Measured with training/scripts/eval_stroke_alignment.ts.
 * 1. A CTC model fires its spike for a character at one end of it: some models at the end (latin-nc),
 *    others at the start (latin-open, the line models). The side is read from this call: where the
 *    spikes fall within the strokes that hold them.
 * 2. Each character owns the frames from the previous spike to its own (end) or from its own spike
 *    to the next one (start); a stroke goes to the character owning most of its frames. With frames
 *    in writing order (ink models, `timeFrames`), a spike alone in its stroke stands for the whole
 *    stroke; with image columns (line models) it does not (measured: 89.8% vs 87.5% for French).
 * 3. Delayed strokes (the dot of an i or the cross of a t, written after the word) are placed by
 *    position instead: the character whose strokes span the stroke's middle (needs strokeBoxes).
 * 4. A character left without a stroke gets the stroke its spike is in.
 */
export function assignStrokes(spans: readonly [number, number][], T: number, frameStrokes: (t: number) => readonly number[],
                              nStrokes: number, boxes?: readonly StrokeBox[], share = true, timeFrames = true): number[][] {
  return align(spans, T, frameStrokes, nStrokes, boxes, share, timeFrames).sets;
}

interface Alignment {
  /** Strokes per character. */
  readonly sets: number[][];
  /** Character per frame (-1: none). */
  readonly owner: Int32Array;
  /** Strokes placed as a whole by position (delayed strokes): stroke -> character. */
  readonly whole: ReadonlyMap<number, number>;
  /** The characters whose spike falls in a stroke. */
  readonly spikeHolders: (s: number) => number[];
}

function align(spans: readonly [number, number][], T: number, frameStrokes: (t: number) => readonly number[],
               nStrokes: number, boxes?: readonly StrokeBox[], share = true, timeFrames = true, lead = 0): Alignment {
  const K = spans.length;
  if (!K) return { sets: [], owner: new Int32Array(T).fill(-1), whole: new Map(), spikeHolders: () => [] };
  const frames: number[][] = Array.from({ length: nStrokes }, () => []);
  for (let t = 0; t < T; t++) for (const s of frameStrokes(t)) frames[s]?.push(t);
  const range = frames.map((f) => (f.length ? [f[0]!, f.at(-1)!] as const : null));
  const spike = spans.map((s) => s[0]);
  // 1. which end
  const rel: number[] = [];
  for (const f of spike) for (const s of frameStrokes(f)) {
    const r = range[s];
    if (r && r[1] > r[0]) rel.push((f - r[0]) / (r[1] - r[0]));
  }
  rel.sort((a, b) => a - b);
  const atEnd = rel.length ? rel[rel.length >> 1]! > 0.5 : false;
  // 2. frames -> character; -1: after the last spike of an end model (nothing owns it). A spike
  // alone in its stroke marks that whole stroke: the boundary moves to the stroke's end (start), so
  // a spike placed early or late inside the stroke (the first symbol is often aligned to frame 0)
  // does not split it.
  const spikesIn = new Map<number, number>();
  for (const f of spike) for (const s of frameStrokes(f)) spikesIn.set(s, (spikesIn.get(s) ?? 0) + 1);
  const mark = spike.map((f) => {
    const own = frameStrokes(f);
    if (!timeFrames || own.length !== 1 || spikesIn.get(own[0]!) !== 1 || !range[own[0]!]) return f;
    return atEnd ? range[own[0]!]![1] : range[own[0]!]![0];
  });
  // a model that fires inside the character rather than at its edge (the Arabic line model: about a
  // quarter in): move the boundary that share of the gap towards the neighbour
  if (lead > 0) {
    const m0 = [...mark];
    for (let k = 0; k < K; k++) {
      if (atEnd && k + 1 < K) mark[k] = m0[k]! + lead * (m0[k + 1]! - m0[k]!);
      if (!atEnd && k > 0) mark[k] = m0[k]! - lead * (m0[k]! - m0[k - 1]!);
    }
  }
  for (let k = 1; k < K; k++) mark[k] = Math.max(mark[k]!, mark[k - 1]!);
  const owner = new Int32Array(T);
  for (let t = 0, k = 0; t < T; t++) {
    if (atEnd) { while (k < K && mark[k]! < t) k++; owner[t] = k < K ? k : -1; }
    else { while (k + 1 < K && mark[k + 1]! <= t) k++; owner[t] = k; }
  }
  const spikeHolders = (s: number) => spike.map((f, k) => (frameStrokes(f).includes(s) ? k : -1)).filter((k) => k >= 0);
  const sets: Set<number>[] = Array.from({ length: K }, () => new Set());
  const whole = new Map<number, number>();
  const placed = new Int32Array(nStrokes).fill(-2); // -2: no frames, -1: by position
  frames.forEach((f, s) => {
    if (!f.length) return;
    const count = new Map<number, number>();
    for (const t of f) count.set(owner[t]!, (count.get(owner[t]!) ?? 0) + 1);
    const [best] = [...count.entries()].sort((a, b) => b[1] - a[1])[0]!;
    if (best < 0) { placed[s] = -1; return; }
    placed[s] = best;
    sets[best]!.add(s);
    // joined-up writing: one stroke holding several letters (each with a spike inside it)
    if (share) for (const [k, n] of count) if (k >= 0 && k !== best && n >= Math.max(2, 0.25 * f.length) && f.includes(spike[k]!)) sets[k]!.add(s);
  });
  // 3. delayed strokes: written back over the word
  if (boxes && boxes.length === nStrokes) {
    const span = (k: number, without: number) => {
      let x0 = Infinity, x1 = -Infinity;
      for (const s of sets[k]!) if (s !== without) { x0 = Math.min(x0, boxes[s]!.x0); x1 = Math.max(x1, boxes[s]!.x1); }
      return [x0, x1] as const;
    };
    let reach = -Infinity;
    const order = [...frames.keys()].filter((s) => frames[s]!.length).sort((a, b) => frames[a]![0]! - frames[b]![0]!);
    for (const s of order) {
      const b = boxes[s]!, mid = (b.x0 + b.x1) / 2;
      const delayed = placed[s] === -1 || mid < reach - 0.15 * Math.max(1, b.x1 - b.x0);
      reach = Math.max(reach, b.x1);
      if (!delayed) continue;
      let best = -1, bestD = Infinity;
      for (let k = 0; k < K; k++) {
        const [x0, x1] = span(k, s);
        if (!(x1 >= x0)) continue;
        const d = mid < x0 ? x0 - mid : mid > x1 ? mid - x1 : -1 / (1 + Math.abs(mid - (x0 + x1) / 2));
        if (d < bestD) { bestD = d; best = k; }
      }
      if (best < 0) continue;
      for (const set of sets) set.delete(s);
      sets[best]!.add(s);
      whole.set(s, best);
    }
  }
  for (const [s, k] of placed.entries()) if (k === -1 && !sets.some((set) => set.has(s))) { sets[K - 1]!.add(s); whole.set(s, K - 1); }
  // 4. nobody left without strokes
  sets.forEach((set, k) => { if (!set.size) for (const s of frameStrokes(spike[k]!)) set.add(s); });
  return { sets: sets.map((set) => [...set].sort((a, b) => a - b)), owner, whole, spikeHolders };
}

/** A piece of one stroke: points from..to (inclusive, indices into the stroke's points). */
export interface InkPiece { readonly strokeId: string; readonly from: number; readonly to: number }

/**
 * The ink of every character as pieces of strokes, for joined-up writing where one stroke holds
 * several letters. Every point gets the character owning its frame (the same ownership as
 * assignStrokes); delayed strokes placed by position stay whole. Runs shorter than `minRun` points
 * join their neighbour. A character without any piece gets its whole strokes.
 * @param pointFrames per stroke: the (fractional) model frame of every point
 */
export function inkPieces(spans: readonly [number, number][], T: number, frameStrokes: (t: number) => readonly number[],
                          strokeIds: readonly string[], pointFrames: (s: number) => ArrayLike<number>,
                          boxes?: readonly StrokeBox[], timeFrames = true, lead = 0, minRun = 3): InkPiece[][] {
  const al = align(spans, T, frameStrokes, strokeIds.length, boxes, true, timeFrames, lead);
  const K = spans.length;
  const out: InkPiece[][] = Array.from({ length: K }, () => []);
  for (let s = 0; s < strokeIds.length; s++) {
    const pf = pointFrames(s);
    const n = pf.length;
    if (!n) continue;
    const w = al.whole.get(s);
    if (w !== undefined) { out[w]!.push({ strokeId: strokeIds[s]!, from: 0, to: n - 1 }); continue; }
    const holders = al.sets.map((set, k) => (set.includes(s) ? k : -1)).filter((k) => k >= 0);
    if (!holders.length) continue;
    // only a stroke holding the spikes of two or more characters is cut; the rest stays whole
    const within = al.spikeHolders(s);
    if (within.length < 2) { for (const k of holders) out[k]!.push({ strokeId: strokeIds[s]!, from: 0, to: n - 1 }); continue; }
    const lo = Math.min(...within), hi = Math.max(...within);
    const ks = Array.from({ length: n }, (_, i) => {
      const k = al.owner[Math.min(T - 1, Math.max(0, Math.round(pf[i]!)))]!;
      return Math.min(hi, Math.max(lo, k < 0 ? K - 1 : k));
    });
    // runs, short ones joined to the previous (or next) run
    const runs: { k: number; from: number; to: number }[] = [];
    ks.forEach((k, i) => { const r = runs.at(-1); if (r && r.k === k) r.to = i; else runs.push({ k, from: i, to: i }); });
    for (let i = 0; i < runs.length && runs.length > 1;) {
      const r = runs[i]!;
      if (r.to - r.from + 1 >= minRun) { i++; continue; }
      const into = i > 0 ? runs[i - 1]! : runs[i + 1]!;
      into.from = Math.min(into.from, r.from); into.to = Math.max(into.to, r.to);
      runs.splice(i, 1);
      if (i > 0 && i < runs.length && runs[i]!.k === runs[i - 1]!.k) { runs[i - 1]!.to = runs[i]!.to; runs.splice(i, 1); }
    }
    for (const r of runs) out[r.k]!.push({ strokeId: strokeIds[s]!, from: r.from, to: r.to });
  }
  out.forEach((pieces, k) => {
    if (pieces.length) return;
    for (const s of al.sets[k] ?? []) out[k]!.push({ strokeId: strokeIds[s]!, from: 0, to: Math.max(0, pointFrames(s).length - 1) });
  });
  return out;
}

export interface StrokeBox { readonly x0: number; readonly x1: number }
