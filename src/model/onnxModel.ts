import type { ModelInput, ModelOutput, RecognitionModel } from "../recognizer.ts";
import type { NotationProfile } from "../notation/profiles.ts";
import { PROFILES } from "../notation/profiles.ts";
import { assignStrokes, assignStrokesV1, treeFromPrediction } from "./adapter.ts";
import type { Alternative, SymbolCandidate } from "../contract/result.ts";
import { attentionBeamSearch, constrainCtc, ctcAlign, greedyAttention, jointBeamSearch, rescoreSearch, type CtcMatrix,
  type DecoderStep } from "./decode.ts";
import { computeFeatures, N_FEATURES } from "./features.ts";

/**
 * A RecognitionModel backed by the exported ONNX graphs (training/scripts/export_onnx.py).
 *
 * The inference runtime is injected, so AsterInk does not depend on a specific one:
 * pass sessions and a tensor constructor from onnxruntime-web (browser, WebGPU/WASM) or
 * onnxruntime-node. Only the minimal surface below is used.
 */
export interface TensorLike {
  readonly data: unknown;
  readonly dims: readonly number[];
}
export interface SessionLike {
  run(feeds: Record<string, TensorLike>): Promise<Record<string, TensorLike>>;
}
export type TensorFactory = (type: "float32" | "int64" | "bool", data: Float32Array | BigInt64Array | Uint8Array,
                             dims: readonly number[]) => TensorLike;

export interface OnnxModelOptions {
  readonly encoder: SessionLike;
  readonly decoder: SessionLike;
  readonly tensor: TensorFactory;
  /** Token list (vocab.json written next to the ONNX files). */
  readonly vocab: readonly string[];
  readonly id?: string;
  readonly version?: string;
  readonly profile?: NotationProfile;
  readonly beam?: number;
  readonly ctcWeight?: number;
  /**
   * "greedy" (default): greedy attention decoding; CTC only aligns tokens to strokes. As
   *   accurate as beam search on MathWriting (report 2026-11-13). With symbol corrections the
   *   constrained CTC must steer the search, so "joint" is used then.
   * "joint": one-pass CTC/attention beam search (one decoder pass per output token, B13).
   * "rescore": CTC prefix beam + one decoder pass (fast, B16; less accurate).
   * "beam": attention beam search over all models (ensemble), with LM rescoring when `lm` is
   *   given. The most accurate mode (report 2026-11-13), at several times the cost of greedy.
   */
  readonly mode?: "greedy" | "rescore" | "joint" | "beam";
  /**
   * Further recognizers with the same vocabulary (an ensemble). Their next-token
   * log-probabilities are averaged with the main model's at every step; CTC alignment and
   * corrections use the main model. Used by "greedy" and "beam".
   */
  readonly members?: readonly { readonly encoder: SessionLike; readonly decoder: SessionLike }[];
  /** Strokes per symbol: "strokes" (default) or "v1", the first version (kept for measuring). */
  readonly strokeAlignment?: "strokes" | "v1";
  /** Per-symbol candidates (one extra decoder pass); default true. */
  readonly symbolCandidates?: boolean;
  /** LaTeX language model (training/scripts/export_lm_onnx.py) for n-best rescoring in "beam" mode. */
  readonly lm?: SessionLike;
  readonly lmWeight?: number;
  readonly lenBonus?: number;
  /** Diagnostics: receives the decoded token ids (e.g. for parity tests against Python). */
  readonly onTokens?: (tokens: readonly number[]) => void;
}

/** LaTeX tokens that only give structure: not listed as symbols. */
const STRUCTURE = new Set(["{", "}", "_", "^", " ", String.raw`\left`, String.raw`\right`]);

export function createOnnxModel(o: OnnxModelOptions): RecognitionModel {
  const index = (t: string) => {
    const i = o.vocab.indexOf(t);
    if (i < 0) throw new Error(`vocab.json lacks ${t}`);
    return i;
  };
  const ids = { blank: index("<blank>"), pad: index("<pad>"), bos: index("<bos>"), eos: index("<eos>") };
  const profile = o.profile ?? PROFILES.standard;
  const i64 = (xs: readonly number[]) => BigInt64Array.from(xs, (x) => BigInt(x));

  return {
    id: o.id ?? "asterink-onnx",
    version: o.version ?? "0",
    scoreKind: "joint_ctc_attention_log_probability",
    calibrated: false,
    async recognize(input: ModelInput, ctx: { readonly signal: AbortSignal }): Promise<ModelOutput> {
      // Relation corrections cannot be enforced yet: say so instead of ignoring them.
      if (input.corrections.some((c) => c.type === "relation"))
        return { notation: { kind: "row", children: [] }, unsupported: "Relation corrections are not supported by this model yet" };
      const f = computeFeatures(input.strokes);
      if (f.length === 0) return { notation: { kind: "row", children: [] } };
      const enc = await o.encoder.run({
        feats: o.tensor("float32", f.data, [1, f.length, N_FEATURES]),
        lengths: o.tensor("int64", i64([f.length]), [1]),
        stroke: o.tensor("int64", i64([...f.strokeOfPoint]), [1, f.length]),
      });
      const T = Number((enc.enc_lengths!.data as BigInt64Array)[0]);
      const V = o.vocab.length;
      const ctcFull = enc.ctc_logprobs!.data as Float32Array;
      const strokeSub = enc.stroke_sub!.data as BigInt64Array;
      const frameStroke = Array.from({ length: T }, (_, t) => Number(strokeSub[t]));
      let ctc: CtcMatrix = { data: ctcFull.subarray(0, T * V), T, V };
      // Symbol corrections become constraints on the CTC posteriors (see constrainCtc).
      const groups: { token: number; frames: number[]; strokes: Set<number> }[] = [];
      const strokeIndex = new Map(input.strokes.map((s, i) => [s.id, i]));
      for (const c of input.corrections) {
        if (c.type !== "symbol") continue;
        const token = o.vocab.indexOf(c.symbol);
        if (token < 0) return { notation: { kind: "row", children: [] }, unsupported: `Unknown symbol in correction: ${c.symbol}` };
        const strokes = new Set(c.strokeIds.map((id) => strokeIndex.get(id)!));
        groups.push({ token, strokes, frames: frameStroke.flatMap((s, t) => (strokes.has(s) ? [t] : [])) });
      }
      if (groups.length) ctc = constrainCtc(ctc, groups, ids.blank);
      // The decoder graph returns (B, L, V): log-probs of the next token after every prefix.
      const decoderOver = (decoder: SessionLike, memory: TensorLike) => {
        const Tp = memory.dims[1]!, d = memory.dims[2]!;
        const memData = memory.data as Float32Array;
        return async (inputs: readonly (readonly number[])[]) => {
          const B = inputs.length, L = inputs[0]!.length;
          const mem = new Float32Array(B * Tp * d);
          for (let b = 0; b < B; b++) mem.set(memData.subarray(0, Tp * d), b * Tp * d);
          const pad = new Uint8Array(B * Tp);
          for (let b = 0; b < B; b++) for (let t = T; t < Tp; t++) pad[b * Tp + t] = 1;
          const out = await decoder.run({
            tokens: o.tensor("int64", i64(inputs.flat()), [B, L]),
            memory: o.tensor("float32", mem, [B, Tp, d]),
            memory_pad: o.tensor("bool", pad, [B, Tp]),
          });
          return out.logprobs!.data as Float32Array;
        };
      };
      const lastOf = (fullFn: (inputs: readonly (readonly number[])[]) => Promise<Float32Array>): DecoderStep =>
        async (prefixes) => {
          const all = await fullFn(prefixes);
          const B = prefixes.length, L = prefixes[0]!.length;
          const rows = new Float32Array(B * V);
          for (let b = 0; b < B; b++) rows.set(all.subarray((b * L + L - 1) * V, (b * L + L) * V), b * V);
          return rows;
        };
      const full = decoderOver(o.decoder, enc.memory!);
      const lastPosition = lastOf(full);
      // Ensemble: every member encodes the same features; the step averages the log-probs.
      const memberSteps: DecoderStep[] = [lastPosition];
      const memberFull = [full];
      for (const m of o.members ?? []) {
        const e = await m.encoder.run({
          feats: o.tensor("float32", f.data, [1, f.length, N_FEATURES]),
          lengths: o.tensor("int64", i64([f.length]), [1]),
          stroke: o.tensor("int64", i64([...f.strokeOfPoint]), [1, f.length]),
        });
        const mf = decoderOver(m.decoder, e.memory!);
        memberFull.push(mf);
        memberSteps.push(lastOf(mf));
      }
      const ensembleStep: DecoderStep = memberSteps.length === 1 ? lastPosition : async (prefixes) => {
        const rows = await Promise.all(memberSteps.map((s) => s(prefixes)));
        const avg = new Float32Array(rows[0]!.length);
        for (const r of rows) for (let k = 0; k < avg.length; k++) avg[k] = avg[k]! + r[k]! / rows.length;
        return avg;
      };
      const lmScorer = o.lm && (async (seqs: readonly (readonly number[])[]) => {
        const L = Math.max(...seqs.map((q) => q.length)) + 1;
        const inp: number[] = [];
        for (const q of seqs) inp.push(ids.bos, ...q, ...Array(L - 1 - q.length).fill(ids.pad));
        const out = await o.lm!.run({ tokens: o.tensor("int64", i64(inp), [seqs.length, L]) });
        const lp = out.logprobs!.data as Float32Array;
        return seqs.map((q, b) => {
          let sum = 0;
          [...q, ids.eos].forEach((tok, i) => { sum += lp[(b * L + i) * V + tok]!; });
          return sum;
        });
      });
      const opts = { beam: o.beam ?? 8, ctcWeight: o.ctcWeight ?? 0.3, signal: ctx.signal,
                      forceCandidates: [...new Set(groups.map((g) => g.token))] };
      const mode = groups.length ? "joint" : (o.mode ?? "greedy");
      const decoded: { tokens: number[]; score: number; nbest?: { tokens: number[]; score: number }[] } = mode === "joint"
        ? await jointBeamSearch(ctc, lastPosition, ids, opts)
        : mode === "rescore"
          ? await rescoreSearch(ctc, full, ids, opts)
          : mode === "beam"
            ? await attentionBeamSearch(ensembleStep, ids, T + 2, {
                beam: o.beam ?? 4, signal: ctx.signal, ...(lmScorer ? { lm: lmScorer } : {}),
                lmWeight: o.lmWeight ?? 0.3, lenBonus: o.lenBonus ?? (lmScorer ? 0.3 : 0) })
            : await greedyAttention(ensembleStep, ids, Math.min(200, T + 2), ctx.signal);  // same cap as Python
      const { tokens, score } = decoded;
      const frames = ctcAlign(ctc, tokens, ids.blank);
      o.onTokens?.(tokens);
      const tokenStrings = tokens.map((k) => o.vocab[k]!);
      const tokenFrames = frames.length === tokens.length ? frames : tokens.map(() => 0);
      // The token emitted inside a corrected group's frames is that symbol: give it exactly its strokes.
      const exclusive = new Map<number, Set<number>>();
      for (const g of groups) {
        const k = tokens.findIndex((tok, i) => tok === g.token && g.frames.includes(tokenFrames[i]!) && !exclusive.has(i));
        if (k >= 0) exclusive.set(k, g.strokes);
      }
      const notation = treeFromPrediction(tokenStrings, tokenFrames, frameStroke, input.strokes, profile, exclusive);
      // Per symbol: the decoder's distribution at that position given the symbols before it
      // (one teacher-forced pass per model, averaged like the ensemble step; special tokens
      // excluded and renormalised; structure tokens such as { } _ ^ are not listed).
      const symbols: SymbolCandidate[] = [];
      if (o.symbolCandidates !== false && tokens.length) {
        const all = await Promise.all(memberFull.map((f) => f([[ids.bos, ...tokens]])));
        const rows = all.length === 1 ? all[0]! : all[0]!.map((_, k) => all.reduce((a, r) => a + r[k]!, 0) / all.length);
        const assigned = (o.strokeAlignment === "v1" ? assignStrokesV1 : assignStrokes)(tokenStrings, tokenFrames, frameStroke, exclusive);
        const special = new Set([ids.blank, ids.pad, ids.bos, ids.eos]);
        tokens.forEach((tok, i) => {
          if (STRUCTURE.has(o.vocab[tok]!)) return;
          let z = 0;
          const ps: [number, number][] = [];
          for (let v = 0; v < V; v++) {
            if (special.has(v)) continue;
            const p = Math.exp(rows[i * V + v]!);
            z += p;
            ps.push([v, p]);
          }
          ps.sort((a, b) => b[1] - a[1]);
          const own = Math.exp(rows[i * V + tok]!) / (z || 1);
          symbols.push({
            token: o.vocab[tok]!, p: own,
            alternatives: ps.filter(([v, p]) => v !== tok && p / (z || 1) >= 0.01).slice(0, 4)
              .map(([v, p]) => ({ token: o.vocab[v]!, p: p / (z || 1) })),
            strokeIds: assigned[i]!.map((k) => input.strokes[k]!.id),
          });
        });
      }
      // Formula alternatives: the other complete readings of the beam, with their share of the probability.
      let alternatives: Alternative[] = [];
      let confidence: number | null = null;
      if (decoded.nbest && decoded.nbest.length > 1) {
        const m = Math.max(...decoded.nbest.map((h) => h.score));
        const e = decoded.nbest.map((h) => Math.exp(h.score - m));
        const Z = e.reduce((a, b) => a + b, 0);
        confidence = e[0]! / Z;
        alternatives = decoded.nbest.slice(1).map((h, k) => ({ h, p: e[k + 1]! / Z })).filter((x) => x.p >= 0.01).slice(0, 4)
          .map(({ h, p }) => {
            const ts = h.tokens.map((k) => o.vocab[k]!);
            const fr = ctcAlign(ctc, h.tokens, ids.blank);
            return { notation: treeFromPrediction(ts, fr.length === ts.length ? fr : ts.map(() => 0), frameStroke, input.strokes, profile),
              score: h.score, p };
          });
      }
      return { notation, score, alternatives, symbols, confidence };
    },
  };
}
