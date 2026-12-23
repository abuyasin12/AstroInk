import { BOS, CharLm, EOS } from "./charLm.ts";

/**
 * CTC prefix beam search with character-LM fusion: a port of ctc_beam_lm in
 * training/asterink_ml/charlm.py. Every added character scores alpha * log P_lm + beta.
 * Same results as Python on the fixture (test/textDecode.test.ts).
 */

const NEG = -Infinity;

function lse(a: number, b: number): number {
  if (a === NEG) return b;
  if (b === NEG) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

export interface CtcBeamOptions {
  readonly lm?: CharLm | null;
  readonly alpha?: number;
  readonly beta?: number;
  readonly beam?: number;
  readonly prune?: number;
}

/**
 * logp: (T, V) row-major log-probabilities, index 0 = blank; itos maps indices to characters
 * (multi-character entries such as "<pad>" never win: they are skipped). Returns the best text
 * in CTC order.
 */
export function ctcBeamLm(logp: Float32Array, T: number, V: number, itos: readonly string[],
                          o: CtcBeamOptions = {}): string {
  return ctcBeamLmNBest(logp, T, V, itos, o)[0]?.text ?? "";
}

/** The final beam, best first: text (CTC order) and total score (CTC + LM, incl. end of text). */
export function ctcBeamLmNBest(logp: Float32Array, T: number, V: number, itos: readonly string[],
                               o: CtcBeamOptions = {}): { text: string; score: number }[] {
  const lm = o.alpha ? o.lm ?? null : null;
  const alpha = o.alpha ?? 0, beta = o.beta ?? 0, beam = o.beam ?? 16, prune = o.prune ?? -12;
  const pad = BOS.repeat(8);
  let beams = new Map<string, [number, number]>([["", [0, NEG]]]);
  const lmScore = new Map<string, number>([["", 0]]);
  for (let t = 0; t < T; t++) {
    const off = t * V;
    const cand: number[] = [];
    for (let v = 0; v < V; v++) if (logp[off + v]! > prune && (v === 0 || [...itos[v]!].length === 1)) cand.push(v);
    const next = new Map<string, [number, number]>();
    const get = (k: string) => { let e = next.get(k); if (!e) { e = [NEG, NEG]; next.set(k, e); } return e; };
    for (const [prefix, [pb, pnb]] of beams) {
      const total = lse(pb, pnb);
      for (const v of cand) {
        const p = logp[off + v]!;
        if (v === 0) { const e = get(prefix); e[0] = lse(e[0], total + p); continue; }
        const c = itos[v]!;
        const last = prefix ? [...prefix].at(-1) : undefined;
        const np = prefix + c;
        if (!lmScore.has(np)) lmScore.set(np, lmScore.get(prefix)! + (lm ? alpha * lm.logp(pad + prefix, c) + beta : 0));
        const e = get(np);
        if (c === last) {
          e[1] = lse(e[1], pb + p);
          const s = get(prefix);
          s[1] = lse(s[1], pnb + p);
        } else e[1] = lse(e[1], total + p);
      }
    }
    beams = new Map([...next.entries()]
      .sort((a, b) => lse(...b[1]) + lmScore.get(b[0])! - (lse(...a[1]) + lmScore.get(a[0])!))
      .slice(0, beam));
  }
  const out: { text: string; score: number }[] = [];
  for (const [prefix, s] of beams) {
    out.push({ text: prefix, score: lse(...s) + lmScore.get(prefix)! + (lm ? alpha * lm.logp(pad + prefix, EOS) : 0) });
  }
  // stable: on equal scores the earlier beam entry wins, as the single-best loop did
  return out.map((h, i) => ({ h, i })).sort((a, b) => b.h.score - a.h.score || a.i - b.i).map((x) => x.h);
}

/** Greedy CTC (no LM): the fastest decoding. */
export function ctcGreedy(logp: Float32Array, T: number, V: number, itos: readonly string[]): string {
  let prev = 0, out = "";
  for (let t = 0; t < T; t++) {
    let k = 0, best = NEG;
    for (let v = 0; v < V; v++) if (logp[t * V + v]! > best) { best = logp[t * V + v]!; k = v; }
    if (k !== prev && k !== 0) out += itos[k]!;
    prev = k;
  }
  return out;
}

/** Arabic-script lines are recognised mirrored: runs of digits / Latin letters come out reversed. */
export function visualOrder(s: string): string {
  return s.replace(/[0-9٠-٩۰-۹A-Za-z]+/g, (m) => [...m].reverse().join(""));
}
