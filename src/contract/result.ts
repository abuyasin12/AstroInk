import type { NotationNode } from "../notation/tree.ts";
import type { MathJson } from "../output/mathjson.ts";

/**
 * Result statuses. There is deliberately no "confirmed" status:
 * the recognizer proposes, a person confirms.
 */
export type RecognitionStatus =
  | "empty" // no ink
  | "proposal" // complete notation; requires confirmation
  | "incomplete" // notation contains unknown or unfinished parts
  | "unsupported" // the model recognized a construct it cannot represent
  | "invalid_input"
  | "cancelled"
  | "internal_error";

export interface RecognitionError {
  readonly code: string;
  readonly message: string;
}

export interface Alternative {
  readonly notation: NotationNode;
  readonly score: number | null;
  /** Share of the probability among the found readings (0..1); see Diagnostics.calibrated. */
  readonly p?: number;
  readonly latex?: string;
  /** The reading as MathML (filled in by the recognizer, like `latex`). */
  readonly mathml?: string;
  /** The reading as a computable formula (MathJSON); null when it cannot be computed. */
  readonly mathjson?: MathJson | null;
}

/** One recognised symbol (LaTeX token) with its candidates and the strokes it was read from. */
export interface SymbolCandidate {
  readonly token: string;
  readonly p: number;
  readonly alternatives: readonly { readonly token: string; readonly p: number }[];
  readonly strokeIds: readonly string[];
}

export interface Diagnostics {
  /** What `score` values mean, e.g. "geometric_distance" or "log_probability". */
  readonly scoreKind: string;
  /** True only when scores were calibrated against held-out data. */
  readonly calibrated: boolean;
  readonly modelId: string;
  readonly modelVersion: string;
  readonly elapsedMs: number;
}

export interface RecognitionResult {
  readonly requestId: string;
  readonly status: RecognitionStatus;
  readonly requiresConfirmation: boolean;
  readonly notation: NotationNode | null;
  readonly alternatives: readonly Alternative[];
  /** Per symbol of the best reading: its probability and the top candidates (empty if not available). */
  readonly symbols: readonly SymbolCandidate[];
  /** Probability of the best reading among the found readings (null if not available). */
  readonly confidence: number | null;
  readonly latex: string;
  readonly mathml: string;
  /** The best reading as a computable formula (MathJSON); null when it cannot be computed. */
  readonly mathjson?: MathJson | null;
  readonly error: RecognitionError | null;
  readonly diagnostics: Diagnostics | null;
}
