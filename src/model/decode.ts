/**
 * Joint CTC/attention beam search and CTC forced alignment; a port of
 * training/asterink_ml/decode.py (design decision B13). Method: Watanabe et al. 2017,
 * "Hybrid CTC/Attention Architecture for End-to-End Speech Recognition" (IEEE JSTSP),
 * implemented from the paper.
 *
 * `ctc` holds frame log-probabilities, row-major (T, V). The attention decoder is passed in
 * as a function so this module stays independent of the inference runtime.
 */

const NEG = -1e30;

function lae(a: number, b: number): number {
  if (a <= NEG / 2) return b;
  if (b <= NEG / 2) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

export interface CtcMatrix {
  readonly data: Float32Array; // (T, V) log-probs
  readonly T: number;
  readonly V: number;
}

export interface SpecialIds {
  readonly blank: number;
  readonly pad: number;
  readonly bos: number;
  readonly eos: number;
}

interface Hyp {
  tokens: number[];
  att: number;
  ctc: number;
  rN: Float64Array;
  rB: Float64Array;
  score: number;
}

/** Log-probabilities over the vocabulary for the next token, one row per prefix. */
export type DecoderStep = (prefixes: readonly (readonly number[])[]) => Promise<Float32Array>;

export interface BeamOptions {
  readonly beam?: number;
  readonly ctcWeight?: number;
  readonly candidatesPerHyp?: number;
  /**
   * Tokens always tried as the next token, besides the decoder's top candidates. Symbol
   * corrections put their symbol here: the constrained CTC forbids everything else in the
   * corrected frames, and the decoder may rank the corrected symbol far below its top-K.
   */
  readonly forceCandidates?: readonly number[];
  readonly signal?: AbortSignal;
}

export function ctcExtend(ctc: CtcMatrix, h: Hyp, c: number, blank: number):
  { psi: number; rN: Float64Array; rB: Float64Array } {
  const { data, T, V } = ctc;
  const last = h.tokens.length ? h.tokens[h.tokens.length - 1] : undefined;
  const rN = new Float64Array(T).fill(NEG);
  const rB = new Float64Array(T).fill(NEG);
  if (!h.tokens.length) rN[0] = data[c]!;
  let psi = rN[0]!;
  for (let t = 1; t < T; t++) {
    const phi = last === c ? h.rB[t - 1]! : lae(h.rN[t - 1]!, h.rB[t - 1]!);
    const lc = data[t * V + c]!;
    rN[t] = lae(rN[t - 1]!, phi) + lc;
    rB[t] = lae(rB[t - 1]!, rN[t - 1]!) + data[t * V + blank]!;
    psi = lae(psi, phi + lc);
  }
  return { psi, rN, rB };
}

function initial(ctc: CtcMatrix, blank: number): Hyp {
  const rB = new Float64Array(ctc.T);
  let acc = 0;
  for (let t = 0; t < ctc.T; t++) { acc += ctc.data[t * ctc.V + blank]!; rB[t] = acc; }
  return { tokens: [], att: 0, ctc: 0, rN: new Float64Array(ctc.T).fill(NEG), rB, score: 0 };
}

function topK(row: Float32Array, offset: number, V: number, k: number): number[] {
  const idx: number[] = [];
  for (let v = 0; v < V; v++) {
    const x = row[offset + v]!;
    if (idx.length < k) { idx.push(v); idx.sort((a, b) => row[offset + b]! - row[offset + a]!); }
    else if (x > row[offset + idx[k - 1]!]!) { idx[k - 1] = v; idx.sort((a, b) => row[offset + b]! - row[offset + a]!); }
  }
  return idx;
}

/**
 * Greedy attention decoding: the most likely next token until EOS, at most `maxLen` tokens
 * (Python: InkRecognizer.greedy). On the MathWriting validation set this is as accurate as
 * joint beam search at a fraction of the cost (development report, 2026-11-13).
 */
export async function greedyAttention(step: DecoderStep, ids: SpecialIds, maxLen: number,
                                      signal?: AbortSignal): Promise<{ tokens: number[]; score: number }> {
  const tokens: number[] = [];
  let score = 0;
  for (let i = 0; i < maxLen; i++) {
    signal?.throwIfAborted();
    const row = await step([[ids.bos, ...tokens]]);
    let best = 0;
    for (let v = 1; v < row.length; v++) if (row[v]! > row[best]!) best = v;
    score += row[best]!;
    if (best === ids.eos) break;
    tokens.push(best);
  }
  return { tokens, score };
}

/** log P(sequence + EOS) for complete token sequences (e.g. a LaTeX language model). */
export type SequenceScorer = (seqs: readonly (readonly number[])[]) => Promise<number[]>;

export interface AttentionBeamOptions {
  readonly beam?: number;
  readonly candidatesPerHyp?: number;
  /** Rescoring of the final n-best by a language model: score + lmWeight * lm + lenBonus * length. */
  readonly lm?: SequenceScorer;
  readonly lmWeight?: number;
  readonly lenBonus?: number;
  readonly signal?: AbortSignal;
}

/**
 * Beam search over attention-decoder log-probabilities only (no CTC), with optional n-best
 * rescoring by a language model; port of decode() in training/scripts/decode_experiments.py
 * (report 2026-11-13). `step` may average several models (an ensemble). The LM only reorders
 * complete candidates the recognizer found itself: used during the search (shallow fusion) it
 * produced truncated or run-on formulas on MathWriting.
 */
export async function attentionBeamSearch(step: DecoderStep, ids: SpecialIds, maxLen: number,
                                          options: AttentionBeamOptions = {}): Promise<{ tokens: number[]; score: number; nbest: { tokens: number[]; score: number }[] }> {
  const beam = options.beam ?? 4, K = options.candidatesPerHyp ?? 16;
  const w = options.lmWeight ?? 0, bonus = options.lenBonus ?? 0;
  let hyps: { tokens: number[]; score: number }[] = [{ tokens: [], score: 0 }];
  const finished: { tokens: number[]; score: number }[] = [];
  let stale = 0;
  for (let len = 0; len < maxLen && hyps.length; len++) {
    options.signal?.throwIfAborted();
    const lp = await step(hyps.map((h) => [ids.bos, ...h.tokens]));
    const V = lp.length / hyps.length;
    const next: { tokens: number[]; score: number }[] = [];
    hyps.forEach((h, i) => {
      for (const b of [ids.blank, ids.pad, ids.bos]) lp[i * V + b] = -1e9;
      let taken = 0;
      for (const c of topK(lp, i * V, V, K)) {
        if (c === ids.eos) { finished.push({ tokens: h.tokens, score: h.score + lp[i * V + c]! }); continue; }
        // the length bonus also counts during the search (as in the Python reference)
        next.push({ tokens: [...h.tokens, c], score: h.score + lp[i * V + c]! + bonus });
        if (++taken >= beam) break;
      }
    });
    if (!next.length) break;
    next.sort((a, b) => b.score - a.score);
    hyps = next.slice(0, beam);
    if (finished.length) {
      const bestDone = Math.max(...finished.map((f) => f.score));
      const behind = hyps.every((h) => h.score < bestDone);
      if (behind && bonus <= 0) break;  // extending only lowers scores
      stale = behind ? stale + 1 : 0;   // with a bonus scores can rise again: allow 3 steps
      if (stale >= 3 || beam === 1) break;
    }
  }
  let pool = finished.length ? finished : hyps;
  if (options.lm && w && pool.length > 1) {
    pool = [...pool].sort((a, b) => b.score - a.score).slice(0, 2 * beam);
    const lm = await options.lm(pool.map((p) => p.tokens));
    pool = pool.map((p, k) => ({ tokens: p.tokens, score: p.score + w * lm[k]! + bonus * p.tokens.length }));
  }
  const best = pool.reduce((a, b) => (b.score > a.score ? b : a));
  // n-best (best first, duplicates removed) for formula alternatives
  const seen = new Set<string>();
  const nbest = [best, ...[...pool].sort((a, b) => b.score - a.score)].filter((h) => {
    const k = h.tokens.join(",");
    return seen.has(k) ? false : (seen.add(k), true);
  });
  return { tokens: best.tokens, score: best.score, nbest };
}

export async function jointBeamSearch(ctc: CtcMatrix, step: DecoderStep, ids: SpecialIds,
                                      options: BeamOptions = {}): Promise<{ tokens: number[]; score: number }> {
  const beam = options.beam ?? 8, w = options.ctcWeight ?? 0.3, K = options.candidatesPerHyp ?? 12;
  const { T, V } = ctc;
  let hyps: Hyp[] = [initial(ctc, ids.blank)];
  const finished: Hyp[] = [];
  for (let len = 0; len < T + 2 && hyps.length; len++) {
    if (options.signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const att = await step(hyps.map((h) => [ids.bos, ...h.tokens]));
    const next: Hyp[] = [];
    hyps.forEach((h, i) => {
      const off = i * V;
      let cands = topK(att, off, V, K).filter((c) => c !== ids.blank && c !== ids.pad && c !== ids.bos);
      if (!cands.includes(ids.eos)) cands = [...cands, ids.eos];
      for (const f of options.forceCandidates ?? []) if (!cands.includes(f)) cands.push(f);
      for (const c of cands) {
        if (c === ids.eos) continue;
        const { psi, rN, rB } = ctcExtend(ctc, h, c, ids.blank);
        const a = h.att + att[off + c]!;
        next.push({ tokens: [...h.tokens, c], att: a, ctc: psi, rN, rB, score: w * psi + (1 - w) * a });
      }
      const pEnd = lae(h.rN[T - 1]!, h.rB[T - 1]!);
      const aEnd = h.att + att[off + ids.eos]!;
      finished.push({ ...h, att: aEnd, ctc: pEnd, score: w * pEnd + (1 - w) * aEnd });
    });
    next.sort((a, b) => b.score - a.score);
    hyps = next.slice(0, beam);
    const bestDone = Math.max(...finished.map((f) => f.score));
    if (hyps.every((h) => h.score < bestDone)) break;  // extending only lowers scores
  }
  const best = finished.reduce((a, b) => (b.score > a.score ? b : a));
  return { tokens: best.tokens, score: best.score };
}

/**
 * CTC prefix beam search without a decoder (rescore mode, B16); port of
 * decode.ctc_prefix_beam. Returns up to `beam` hypotheses with log P_ctc, best first.
 */
export function ctcPrefixBeam(ctc: CtcMatrix, blank: number, beam = 8, prune = -12):
  { tokens: number[]; logp: number }[] {
  const { data, T, V } = ctc;
  let beams = new Map<string, { tokens: number[]; pb: number; pnb: number }>([["", { tokens: [], pb: 0, pnb: NEG }]]);
  for (let t = 0; t < T; t++) {
    const off = t * V;
    const cands: number[] = [];
    for (let c = 0; c < V; c++) if (c !== blank && data[off + c]! > prune) cands.push(c);
    const next = new Map<string, { tokens: number[]; pb: number; pnb: number }>();
    const add = (tokens: number[], pb: number, pnb: number) => {
      const key = tokens.join(",");
      const cur = next.get(key);
      if (cur) { cur.pb = lae(cur.pb, pb); cur.pnb = lae(cur.pnb, pnb); } else next.set(key, { tokens, pb, pnb });
    };
    for (const h of beams.values()) {
      const total = lae(h.pb, h.pnb);
      add(h.tokens, total + data[off + blank]!, NEG);
      const last = h.tokens.length ? h.tokens[h.tokens.length - 1] : undefined;
      for (const c of cands) {
        const lc = data[off + c]!;
        if (c === last) {
          add(h.tokens, NEG, h.pnb + lc);           // repeat without blank: same prefix
          add([...h.tokens, c], NEG, h.pb + lc);    // repeat after blank: a new token
        } else add([...h.tokens, c], NEG, total + lc);
      }
    }
    beams = new Map([...next.entries()].sort((a, b) => lae(b[1].pb, b[1].pnb) - lae(a[1].pb, a[1].pnb)).slice(0, beam));
  }
  return [...beams.values()].map((h) => ({ tokens: h.tokens, logp: lae(h.pb, h.pnb) })).sort((a, b) => b.logp - a.logp);
}

/** Full decoder output for a batch of token sequences: (B, L, V) log-probs, row-major. */
export type DecoderFull = (inputs: readonly (readonly number[])[]) => Promise<Float32Array>;

/**
 * Rescore mode (B16): CTC prefix beam, then one teacher-forced decoder pass over the n-best.
 * Score = w * log P_ctc + (1 - w) * log P_att(tokens + EOS).
 */
export async function rescoreSearch(ctc: CtcMatrix, decoder: DecoderFull, ids: SpecialIds,
                                    options: BeamOptions = {}): Promise<{ tokens: number[]; score: number }> {
  const w = options.ctcWeight ?? 0.3;
  const nbest = ctcPrefixBeam(ctc, ids.blank, options.beam ?? 8);
  if (!nbest.length) return { tokens: [], score: NEG };
  const L = Math.max(...nbest.map((h) => h.tokens.length)) + 1;
  const inputs = nbest.map((h) => [ids.bos, ...h.tokens, ...Array(L - 1 - h.tokens.length).fill(ids.pad)]);
  const lp = await decoder(inputs);
  const V = ctc.V;
  let best = { tokens: nbest[0]!.tokens, score: -Infinity };
  nbest.forEach((h, b) => {
    const target = [...h.tokens, ids.eos];
    let att = 0;
    for (let i = 0; i < target.length; i++) att += lp[(b * L + i) * V + target[i]!]!;
    const score = w * h.logp + (1 - w) * att;
    if (score > best.score) best = { tokens: h.tokens, score };
  });
  return best;
}

/**
 * Apply symbol corrections ("these strokes are symbol X") as constraints on the CTC
 * log-probs, before decoding (architecture.md, principle 3). For each corrected group the
 * first contiguous run of its frames may emit only X (so X is emitted exactly once there);
 * further runs of the same group (e.g. a dot written later) may emit only blank. Returns a
 * new matrix; the input is not modified.
 *
 * @param groups token id + the frames whose stroke belongs to the corrected strokes
 */
export function constrainCtc(ctc: CtcMatrix, groups: readonly { token: number; frames: readonly number[] }[],
                             blank: number): CtcMatrix {
  const data = new Float32Array(ctc.data);
  const { V } = ctc;
  const only = (t: number, k: number) => {
    data.fill(NEG, t * V, (t + 1) * V);
    data[t * V + k] = 0;
  };
  for (const g of groups) {
    const frames = [...g.frames].sort((a, b) => a - b);
    if (!frames.length) continue;
    let run = 0;
    frames.forEach((f, i) => {
      if (i > 0 && f !== frames[i - 1]! + 1) run++;
      only(f, run === 0 ? g.token : blank);
    });
  }
  return { data, T: ctc.T, V };
}

/** Viterbi forced alignment: first encoder frame of every token ([] if impossible). */
export function ctcAlign(ctc: CtcMatrix, tokens: readonly number[], blank: number): number[] {
  const { data, T, V } = ctc;
  if (!tokens.length) return [];
  const ext = [blank];
  for (const t of tokens) ext.push(t, blank);
  const S = ext.length;
  const dp = new Float64Array(T * S).fill(NEG);
  const bp = new Int32Array(T * S);
  dp[0] = data[blank]!;
  dp[1] = data[ext[1]!]!;
  for (let t = 1; t < T; t++) {
    for (let s = 0; s < S; s++) {
      let v = dp[(t - 1) * S + s]!, arg = s;
      if (s >= 1 && dp[(t - 1) * S + s - 1]! > v) { v = dp[(t - 1) * S + s - 1]!; arg = s - 1; }
      if (s >= 2 && ext[s] !== blank && ext[s] !== ext[s - 2] && dp[(t - 1) * S + s - 2]! > v) {
        v = dp[(t - 1) * S + s - 2]!; arg = s - 2;
      }
      dp[t * S + s] = v + data[t * V + ext[s]!]!;
      bp[t * S + s] = arg;
    }
  }
  let s = dp[(T - 1) * S + S - 1]! >= dp[(T - 1) * S + S - 2]! ? S - 1 : S - 2;
  if (dp[(T - 1) * S + s]! <= NEG / 2) return [];
  const path = new Int32Array(T);
  path[T - 1] = s;
  for (let t = T - 1; t > 0; t--) { s = bp[t * S + s]!; path[t - 1] = s; }
  const frames: number[] = [];
  let seen = -1;
  for (let t = 0; t < T; t++) {
    const st = path[t]!;
    if (st % 2 === 1 && st !== seen && st > seen) { frames.push(t); seen = st; }
  }
  return frames;
}
