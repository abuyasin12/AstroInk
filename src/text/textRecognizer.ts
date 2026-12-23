import type { Stroke } from "../contract/ink.ts";
import { computeFeatures, N_FEATURES } from "../model/features.ts";
import type { SessionLike, TensorFactory } from "../model/onnxModel.ts";
import type { CharLm } from "./charLm.ts";
import { type Calibration, type StrokeAlignment, type TextCandidates, textCandidates, UNCALIBRATED } from "./candidates.ts";
import { ctcBeamLmNBest } from "./ctcLm.ts";
import { renderLineImage } from "./lineImage.ts";

/**
 * Handwritten text recognition from pen strokes, with the exported text models:
 * - kind "ink": stroke models (Latin script: UNIPEN/PluColl/BRUSH; Chinese: CASIA). The encoder
 *   graph of training/scripts/export_onnx.py; only its CTC head is used for text (the attention
 *   decoder learns repeated training texts by heart, report 2026-11-14).
 * - kind "lines": line-image models (Arabic: KHATT/OnlineKhatt/Muharaf; French: RIMES), graph of
 *   training/scripts/export_lines_onnx.py; the strokes are drawn as a 64 px line image first.
 * Decoding: CTC prefix beam search with a character LM (training/scripts/export_charlm.py) when
 * one is given, else greedy CTC. alpha/beta: the values chosen on the dev sets (results.json).
 */
export interface TextModelOptions {
  readonly kind: "ink" | "lines";
  readonly session: SessionLike;
  /**
   * Further models with the same alphabet (online tier: an ensemble). Their per-frame
   * probabilities are averaged with the main model's, as in lm_decode_lines.py / lm_decode_ink.py.
   */
  readonly members?: readonly SessionLike[];
  readonly tensor: TensorFactory;
  /** vocab.json (ink) or itos.json (lines): index -> character, 0 = CTC blank. */
  readonly itos: readonly string[];
  readonly lm?: CharLm | null;
  readonly alpha?: number;
  readonly beta?: number;
  readonly beam?: number;
  /** Characters below this log-probability in a frame are not expanded (speed; default -8). */
  readonly prune?: number;
  /** Right-to-left script (Arabic): mirrored line image, digit/Latin runs put back in order. */
  readonly rtl?: boolean;
  /** Ink models: resampling step in letter heights (Latin 0.15, Chinese 0.4). */
  readonly step?: number;
  readonly penWidth?: number;
  /** Temperatures fitted on held-out data (manifest.json "calibration"); default: uncalibrated. */
  readonly calibration?: Calibration;
  /** Candidates per character / word / line: at most this many (default 5) ... */
  readonly topK?: number;
  /** ... with at least this probability (default 0.01). */
  readonly minP?: number;
  /** How strokes are given to characters (candidates.ts, StrokeAlignment); default "strokes". */
  readonly alignment?: StrokeAlignment;
  /** Where the model fires inside a character, for the ink pieces (manifest spike_lead). */
  readonly spikeLead?: number;
  /** Diagnostics (training/scripts/eval_stroke_alignment.ts): the model output of every call. */
  readonly onFrames?: (d: { logp: Float32Array; T: number; V: number; frameStrokes: (t: number) => readonly number[];
    pointFrames: (s: number) => ArrayLike<number> }) => void;
}

/**
 * The best reading (text, display order) plus candidates with probabilities per line, word and
 * character, and for every character the ids of the strokes it was read from.
 */
export interface TextResult extends TextCandidates {
  /** Model frames (diagnostics). */
  readonly frames: number;
  readonly ms: number;
}

export interface TextRecognizer {
  recognize(strokes: readonly Stroke[]): Promise<TextResult>;
}

const i64 = (xs: ArrayLike<number>) => BigInt64Array.from(Array.from(xs), (x) => BigInt(x));

export function createTextRecognizer(o: TextModelOptions): TextRecognizer {
  const V = o.itos.length;
  /**
   * Beam search (with the LM when given; without it the best beam equals greedy CTC up to rare
   * ties) and the candidates from the final beam.
   */
  const decode = (lp: Float32Array, T: number, strokes: readonly Stroke[], frameStrokes: (t: number) => readonly number[],
                  spatial: boolean, pointFrames: (s: number) => ArrayLike<number>): TextCandidates => {
    o.onFrames?.({ logp: lp, T, V, frameStrokes, pointFrames });
    const nbest = ctcBeamLmNBest(lp, T, V, o.itos, { lm: o.lm ?? null, alpha: o.lm ? o.alpha ?? 0 : 0,
      beta: o.lm ? o.beta ?? 0 : 0, beam: o.beam ?? 8, prune: o.prune ?? -8 });
    return textCandidates({ logp: lp, T, V, itos: o.itos, nbest, rtl: o.rtl, strokeIds: strokes.map((s) => s.id), frameStrokes, framesInTime: o.kind === "ink", pointFrames, spikeLead: o.spikeLead,
      strokeBoxes: spatial ? strokes.map((s) => ({ x0: Math.min(...s.points.map((p) => p.x)), x1: Math.max(...s.points.map((p) => p.x)) })) : undefined,
      alignment: o.alignment, calibration: o.calibration ?? UNCALIBRATED, topK: o.topK, minP: o.minP });
  };
  const empty = (): TextResult => ({ ...textCandidates({ logp: new Float32Array(0), T: 0, V, itos: o.itos, nbest: [],
    calibration: o.calibration }), frames: 0, ms: 0 });
  const sessions = [o.session, ...(o.members ?? [])];
  /** Average the probabilities of all sessions; returns log-probs of the first T frames. */
  const ensemble = (outs: Float32Array[], T: number): Float32Array => {
    if (outs.length === 1) return outs[0]!.subarray(0, T * V);
    const avg = new Float32Array(T * V);
    for (const lp of outs) for (let i = 0; i < T * V; i++) avg[i]! += Math.exp(lp[i]!) / outs.length;
    for (let i = 0; i < T * V; i++) avg[i] = Math.log(avg[i]! + 1e-9);
    return avg;
  };
  return {
    async recognize(strokes) {
      const t0 = performance.now();
      if (o.kind === "ink") {
        const f = computeFeatures(strokes, o.step ?? 0.15);
        if (f.length === 0) return empty();
        const feeds = {
          feats: o.tensor("float32", f.data, [1, f.length, N_FEATURES]),
          lengths: o.tensor("int64", i64([f.length]), [1]),
          stroke: o.tensor("int64", i64(f.strokeOfPoint), [1, f.length]),
        };
        const outs = await Promise.all(sessions.map((s) => s.run(feeds)));
        const T = Number((outs[0]!["enc_lengths"]!.data as BigInt64Array | Int32Array)[0]);
        const lp = ensemble(outs.map((x) => x["ctc_logprobs"]!.data as Float32Array), T);
        // stroke_sub: per encoder frame the index of the input stroke it came from
        const sub = outs[0]!["stroke_sub"]?.data as BigInt64Array | Int32Array | undefined;
        const frameStrokes = (t: number): readonly number[] => (sub && strokes[Number(sub[t])] ? [Number(sub[t])] : []);
        // a point's frame: its share of the stroke's length, spread over the stroke's frames
        const first = new Map<number, number>(), last = new Map<number, number>();
        for (let t = 0; t < T; t++) for (const k of frameStrokes(t)) { if (!first.has(k)) first.set(k, t); last.set(k, t); }
        const pointFrames = (k: number): ArrayLike<number> => {
          const pts = strokes[k]?.points ?? [];
          const out = new Float64Array(pts.length).fill(-1);
          const a = first.get(k), b = last.get(k);
          if (a === undefined || b === undefined) return out;
          const cum = [0];
          for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1]! + Math.hypot(pts[i]!.x - pts[i - 1]!.x, pts[i]!.y - pts[i - 1]!.y));
          const L = cum.at(-1)! || 1;
          for (let i = 0; i < pts.length; i++) out[i] = a + (cum[i]! / L) * (b - a + 1) - 0.5;
          return out;
        };
        return { ...decode(lp, T, strokes, frameStrokes, !o.rtl, pointFrames), frames: T, ms: performance.now() - t0 };
      }
      const img = renderLineImage(strokes, { rtl: o.rtl, penWidth: o.penWidth });
      const W = Math.ceil(img.width / 4) * 4;
      const x = new Float32Array(64 * W);
      for (let y = 0; y < 64; y++) x.set(img.data.subarray(y * img.width, (y + 1) * img.width), y * W);
      const outs = await Promise.all(sessions.map((s) => s.run({ image: o.tensor("float32", x, [1, 1, 64, W]) })));
      const datas = outs.map((r) => r["logprobs"]!.data as Float32Array);
      const T = Math.min(Math.floor(img.width / 4), ...datas.map((d) => Math.floor(d.length / V)));
      const lp = ensemble(datas, T);
      // frame t reads image columns [4t, 4t + 4) (mirrored for rtl); a stroke belongs to a region
      // when one of its points falls in the region's columns (2 px slack for the pen width)
      const cols = strokes.map((s) => s.points.map((p) => {
        const c = img.column(p.x);
        return o.rtl ? img.width - 1 - c : c;
      }));
      const byFrame: number[][] = Array.from({ length: T }, () => []);
      cols.forEach((cs, i) => {
        const fs = new Set<number>();
        for (const c of cs) for (let t = Math.floor((c - 6) / 4) + 1; t <= Math.floor((c + 2) / 4); t++) if (t >= 0 && t < T) fs.add(t);
        for (const t of fs) byFrame[t]!.push(i);
      });
      // frame t reads columns [4t, 4t + 4)
      const pointFrames = (k: number): ArrayLike<number> => Float64Array.from(cols[k] ?? [], (c) => (c - 1.5) / 4);
      return { ...decode(lp, T, strokes, (t) => byFrame[t] ?? [], false, pointFrames), frames: T, ms: performance.now() - t0 };
    },
  };
}
