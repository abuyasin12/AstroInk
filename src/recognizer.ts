import { DEFAULT_LIMITS, InkValidationError, validateInk, type InkLimits, type Stroke } from "./contract/ink.ts";
import type { Alternative, RecognitionResult, RecognitionStatus, SymbolCandidate } from "./contract/result.ts";
import { PROFILES, type NotationProfile } from "./notation/profiles.ts";
import { isIncomplete, type NotationNode } from "./notation/tree.ts";
import { toLatex } from "./output/latex.ts";
import { toMathJson } from "./output/mathjson.ts";
import { toMathML } from "./output/mathml.ts";

/**
 * A user correction, applied by the model as a *constraint* during recognition
 * (not as a patch afterwards), so the rest of the formula can adapt to it.
 */
export type Correction =
  | { readonly type: "symbol"; readonly strokeIds: readonly string[]; readonly symbol: string }
  | {
      readonly type: "relation";
      readonly from: readonly string[];
      readonly to: readonly string[];
      readonly relation: "superscript" | "subscript" | "right" | "above" | "below" | "inside";
    };

export interface ModelInput {
  readonly strokes: readonly Stroke[];
  readonly corrections: readonly Correction[];
}

export interface ModelOutput {
  readonly notation: NotationNode;
  readonly score?: number | null;
  readonly alternatives?: readonly Alternative[];
  readonly symbols?: readonly SymbolCandidate[];
  readonly confidence?: number | null;
  /** Set when the model saw a construct it cannot represent. */
  readonly unsupported?: string;
}

/** The interface every recognition model implements. */
export interface RecognitionModel {
  readonly id: string;
  readonly version: string;
  readonly scoreKind: string;
  readonly calibrated: boolean;
  recognize(input: ModelInput, context: { readonly signal: AbortSignal }): Promise<ModelOutput>;
}

export interface RecognizerOptions {
  readonly model: RecognitionModel;
  readonly notationProfile?: NotationProfile;
  readonly limits?: InkLimits;
}

export interface RecognitionRequest {
  readonly requestId: string;
  readonly strokes: unknown;
  readonly corrections?: readonly Correction[];
}

export interface Recognizer {
  recognize(request: RecognitionRequest, options?: { signal?: AbortSignal }): Promise<RecognitionResult>;
}

export function createRecognizer(options: RecognizerOptions): Recognizer {
  const { model } = options;
  const profile = options.notationProfile ?? PROFILES.standard;
  const limits = options.limits ?? DEFAULT_LIMITS;

  return {
    async recognize(request, { signal = new AbortController().signal } = {}) {
      const started = performance.now();
      const base = { requestId: request.requestId, alternatives: [] as readonly Alternative[],
        symbols: [] as readonly SymbolCandidate[], confidence: null };
      const diagnostics = () => ({
        scoreKind: model.scoreKind,
        calibrated: model.calibrated,
        modelId: model.id,
        modelVersion: model.version,
        elapsedMs: performance.now() - started,
      });
      const failure = (status: RecognitionStatus, code: string, message: string): RecognitionResult => ({
        ...base,
        status,
        requiresConfirmation: false,
        notation: null,
        latex: "",
        mathml: "",
        error: { code, message },
        diagnostics: diagnostics(),
      });

      let strokes: readonly Stroke[];
      try {
        strokes = validateInk(request.strokes, limits);
        validateCorrections(request.corrections ?? [], strokes);
      } catch (error) {
        if (error instanceof InkValidationError) return failure("invalid_input", error.code, error.message);
        throw error;
      }
      if (strokes.every((s) => s.points.length === 0))
        return { ...failure("empty", "EMPTY", "No ink"), error: null };
      if (signal.aborted) return failure("cancelled", "CANCELLED", "Request was cancelled");

      let output: ModelOutput;
      try {
        output = await model.recognize({ strokes, corrections: request.corrections ?? [] }, { signal });
      } catch (error) {
        if (signal.aborted) return failure("cancelled", "CANCELLED", "Request was cancelled");
        return failure("internal_error", "MODEL_ERROR", error instanceof Error ? error.message : String(error));
      }
      if (signal.aborted) return failure("cancelled", "CANCELLED", "Request was cancelled");
      if (output.unsupported) return failure("unsupported", "UNSUPPORTED", output.unsupported);

      const status: RecognitionStatus = isIncomplete(output.notation) ? "incomplete" : "proposal";
      return {
        ...base,
        status,
        requiresConfirmation: status === "proposal",
        notation: output.notation,
        alternatives: (output.alternatives ?? []).map((a) => ({ ...a, latex: a.latex ?? toLatex(a.notation, { profile }), mathml: toMathML(a.notation, { profile }), mathjson: toMathJson(a.notation) })),
        symbols: output.symbols ?? [],
        confidence: output.confidence ?? null,
        latex: toLatex(output.notation, { profile }),
        mathml: toMathML(output.notation, { profile }),
        mathjson: toMathJson(output.notation),
        error: null,
        diagnostics: diagnostics(),
      };
    },
  };
}

function validateCorrections(corrections: readonly Correction[], strokes: readonly Stroke[]): void {
  if (!Array.isArray(corrections))
    throw new InkValidationError("INVALID_INPUT", "Corrections must be an array");
  const known = new Set(strokes.map((s) => s.id));
  const usedInSymbols = new Set<string>();
  const check = (ids: unknown) => {
    if (!Array.isArray(ids) || ids.length === 0 || !ids.every((id) => typeof id === "string" && known.has(id)))
      throw new InkValidationError("INVALID_INPUT", "A correction refers to unknown strokes");
  };
  for (const c of corrections) {
    if (c?.type === "symbol") {
      check(c.strokeIds);
      if (typeof c.symbol !== "string" || c.symbol.length === 0)
        throw new InkValidationError("INVALID_INPUT", "A symbol correction needs a symbol");
      for (const id of c.strokeIds) {
        if (usedInSymbols.has(id))
          throw new InkValidationError("INVALID_INPUT", `Stroke "${id}" is in two symbol corrections`);
        usedInSymbols.add(id);
      }
    } else if (c?.type === "relation") {
      check(c.from);
      check(c.to);
    } else throw new InkValidationError("INVALID_INPUT", "Unknown correction type");
  }
}
