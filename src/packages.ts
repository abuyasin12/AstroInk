import type { Stroke } from "./contract/ink.ts";
import type { NotationNode } from "./notation/tree.ts";
import type { MathJson } from "./output/mathjson.ts";
import { plotOf, type Plot } from "./compute/plot.ts";
import type { SymbolCandidate } from "./contract/result.ts";
import { createRecognizer } from "./recognizer.ts";
import { createOnnxModel } from "./model/onnxModel.ts";
import type { SessionLike, TensorFactory } from "./model/onnxModel.ts";
import { CharLm, type CharLmData } from "./text/charLm.ts";
import type { Calibration, Candidate, WordResult } from "./text/candidates.ts";
import { createTextRecognizer } from "./text/textRecognizer.ts";
import { recognizeShapes, type ShapeResult } from "./shapes/recognize.ts";

/**
 * One entry point for every kind of handwriting AsterInk recognises: mathematics, the trained
 * scripts (Latin, Chinese, French, Arabic) and drawn shapes. The user chooses the script; the
 * package (offline or online tier) comes from runs/release/text (training/scripts/make_text_release.py).
 * Shapes need no model files: SHAPES_PACKAGE is built in.
 */
export type Script = "math" | "latin" | "chinese" | "french" | "arabic" | "shapes";
export const SCRIPTS: readonly Script[] = ["math", "latin", "chinese", "french", "arabic", "shapes"];

export interface PackageManifest {
  readonly name: string;
  readonly kind: "math" | "ink" | "lines" | "shapes";
  readonly script: Script;
  readonly tier: "offline" | "online";
  readonly license: string;
  readonly calibration?: Calibration | null;
  // text packages
  readonly models: readonly (string | { encoder: string; decoder: string })[];
  readonly alphabet?: string;
  readonly lm?: string | null;
  readonly alpha?: number;
  /** Where the model fires inside a character (candidates.ts inkPieces); default 0. */
  readonly spike_lead?: number;
  readonly beta?: number;
  readonly rtl?: boolean;
  readonly step?: number | null;
  // math packages
  readonly vocab?: string;
  readonly mode?: "greedy" | "beam";
  readonly beam?: number | null;
  readonly lm_weight?: number | null;
  readonly len_bonus?: number | null;
}

/** How the host loads package files (browser: fetch + onnxruntime-web; server: fs + onnxruntime-node). */
export interface PackageLoader {
  session(file: string): Promise<SessionLike>;
  /** Parses JSON; files ending in .gz are gunzipped first. */
  json(file: string): Promise<unknown>;
  readonly tensor: TensorFactory;
}

/** The same shape for every script: what the app shows and what the API stores. */
export interface InkResult {
  readonly script: Script;
  readonly package: string;
  /** Best reading: text in display order, or LaTeX for mathematics. */
  readonly text: string;
  /** Probability of the best reading among the readings found (null: not available). */
  readonly confidence: number | null;
  readonly calibrated: boolean;
  /** Other readings of the whole line / formula, with probabilities. */
  readonly alternatives: readonly Candidate[];
  /** Text: words with alternatives and per-character candidates (and stroke ids). */
  readonly words?: readonly WordResult[];
  /** Mathematics: symbols with candidates (and stroke ids), the notation tree and MathML. */
  readonly symbols?: readonly SymbolCandidate[];
  /** A formula: its tree, MathML, the computable formula (MathJSON, null if not computable) and what graph it gives. */
  readonly math?: { readonly status: string; readonly notation: NotationNode | null; readonly mathml: string; readonly mathjson: MathJson | null; readonly plot: Plot | null };
  /** Shapes: candidates with the clean shape (geometry + SVG path); `text` is the best shape's key, e.g. "square". */
  readonly shapes?: ShapeResult;
  /** How the stroke ids per character / symbol were found; see STROKE_ALIGNMENT. */
  readonly strokeAlignment: StrokeAlignmentInfo;
  readonly ms: number;
}

/**
 * The ink per character or symbol ("aanwijzen": strokeIds, and for text also `ink`, pieces of
 * strokes for joined-up writing) is derived from where the model fires (candidates.ts), not checked
 * by a person. Measured on ink with a known character for every point (docs/stroke-alignment.md,
 * analysis/alignment/results.json, 2026-11-15). So: never train on it as if it were a label while
 * `verified` is false (the text itself, accepted by the writer, is fine).
 */
export interface StrokeAlignmentInfo {
  readonly method: string;
  readonly verified: false;
}
export const STROKE_ALIGNMENT: StrokeAlignmentInfo = { method: "ctc-strokes+pieces-2026-11-15", verified: false };
/** Shapes: all ink of a request is one shape. */
export const SHAPE_ALIGNMENT: StrokeAlignmentInfo = { method: "whole-ink", verified: false };

/** The geometric shape recognizer (src/shapes), small and fast enough for the offline tier; no files. */
export const SHAPES_PACKAGE: PackageManifest = Object.freeze({
  name: "shapes-geometric-v1", kind: "shapes", script: "shapes", tier: "offline", license: "PolyForm-Noncommercial-1.0.0", models: [],
});

export interface InkRecognizer {
  readonly manifest: PackageManifest;
  recognize(strokes: readonly Stroke[], o?: { signal?: AbortSignal }): Promise<InkResult>;
}

/** `alignment`: how strokes are given to characters; only for measuring (default: the current method). */
export async function loadPackage(m: PackageManifest, load: PackageLoader,
                                  opts: { alignment?: "regions" | "strokes" } = {}): Promise<InkRecognizer> {
  const calibrated = m.calibration?.calibrated ?? false;
  if (m.kind === "shapes") {
    return {
      manifest: m,
      async recognize(strokes) {
        const t0 = performance.now();
        const r = recognizeShapes(strokes);
        const [best, ...rest] = r.status === "proposal" ? r.candidates : [];
        return {
          script: "shapes", package: m.name, text: best?.shape ?? "", confidence: best ? best.p : null, calibrated: false,
          alternatives: (best ? rest : r.candidates).map((c) => ({ text: c.shape, p: c.p })), shapes: r,
          strokeAlignment: SHAPE_ALIGNMENT, ms: performance.now() - t0,
        };
      },
    };
  }
  if (m.kind === "math") {
    const pairs = await Promise.all(m.models.map(async (x) => {
      const p = x as { encoder: string; decoder: string };
      return { encoder: await load.session(p.encoder), decoder: await load.session(p.decoder) };
    }));
    const vocab = (await load.json(m.vocab ?? "vocab.json")) as string[];
    const lm = m.lm ? await load.session(m.lm) : undefined;
    const model = createOnnxModel({
      id: m.name, encoder: pairs[0]!.encoder, decoder: pairs[0]!.decoder, members: pairs.slice(1), tensor: load.tensor,
      vocab, mode: m.mode ?? "greedy", beam: m.beam ?? 4, ...(lm ? { lm } : {}), lmWeight: m.lm_weight ?? 0.3,
      lenBonus: m.len_bonus ?? 0, strokeAlignment: opts.alignment === "regions" ? "v1" : "strokes",
    });
    const rec = createRecognizer({ model });
    return {
      manifest: m,
      async recognize(strokes, o = {}) {
        const t0 = performance.now();
        const r = await rec.recognize({ requestId: "", strokes }, o.signal ? { signal: o.signal } : {});
        return {
          script: "math", package: m.name, text: r.latex, confidence: r.confidence, calibrated,
          alternatives: r.alternatives.map((a) => ({
            text: a.latex ?? "", p: a.p ?? 0, ...(a.mathml ? { mathml: a.mathml } : {}),
            mathjson: a.mathjson ?? null, plot: plotOf(a.mathjson ?? null),
          })),
          symbols: r.symbols,
          math: { status: r.status, notation: r.notation, mathml: r.mathml, mathjson: r.mathjson ?? null, plot: plotOf(r.mathjson ?? null) },
          strokeAlignment: STROKE_ALIGNMENT, ms: performance.now() - t0,
        };
      },
    };
  }
  const sessions = await Promise.all(m.models.map((f) => load.session(f as string)));
  const itos = (await load.json(m.alphabet ?? "alphabet.json")) as string[];
  const lm = m.lm ? new CharLm((await load.json(m.lm)) as CharLmData) : null;
  const rec = createTextRecognizer({
    kind: m.kind, session: sessions[0]!, members: sessions.slice(1), tensor: load.tensor, itos, lm,
    alpha: m.alpha, beta: m.beta, rtl: m.rtl, step: m.step ?? undefined, calibration: m.calibration ?? undefined,
    alignment: opts.alignment, spikeLead: m.spike_lead ?? 0,
  });
  return {
    manifest: m,
    async recognize(strokes) {
      const r = await rec.recognize(strokes);
      return {
        script: m.script, package: m.name, text: r.text, confidence: r.text ? r.confidence : null, calibrated,
        alternatives: r.lines.filter((l) => l.text !== r.text), words: r.words, strokeAlignment: STROKE_ALIGNMENT, ms: r.ms,
      };
    },
  };
}
