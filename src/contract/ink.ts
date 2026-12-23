/**
 * Digital ink input: strokes with stable IDs and finite points.
 *
 * The recognizer never mutates its input. `validateInk` returns a frozen deep copy,
 * so later pipeline stages can refer to strokes by ID without defensive copying.
 */

export interface InkPoint {
  readonly x: number;
  readonly y: number;
  /** Optional timestamp in milliseconds. */
  readonly t?: number;
  /** Optional pressure in the range 0..1. */
  readonly p?: number;
}

export interface Stroke {
  /** Stable identifier chosen by the caller (e.g. the whiteboard object ID). */
  readonly id: string;
  readonly points: readonly InkPoint[];
}

export interface InkLimits {
  readonly maxStrokes: number;
  readonly maxPoints: number;
  readonly maxCoordinate: number;
  readonly maxIdLength: number;
}

export const DEFAULT_LIMITS: InkLimits = Object.freeze({
  maxStrokes: 256,
  maxPoints: 50_000,
  maxCoordinate: 1e7,
  maxIdLength: 200,
});

export type InkErrorCode = "INVALID_INPUT" | "INPUT_LIMIT";

export class InkValidationError extends Error {
  readonly code: InkErrorCode;
  constructor(code: InkErrorCode, message: string) {
    super(message);
    this.name = "InkValidationError";
    this.code = code;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finite(value: unknown, limit: number): value is number {
  return typeof value === "number" && Number.isFinite(value) && Math.abs(value) <= limit;
}

/**
 * Validate untrusted ink and return a frozen copy.
 * Throws `InkValidationError` with a named code; never silently drops data.
 */
export function validateInk(input: unknown, limits: InkLimits = DEFAULT_LIMITS): readonly Stroke[] {
  if (!Array.isArray(input)) throw new InkValidationError("INVALID_INPUT", "Strokes must be an array");
  if (input.length > limits.maxStrokes)
    throw new InkValidationError("INPUT_LIMIT", `More than ${limits.maxStrokes} strokes`);

  const seen = new Set<string>();
  let total = 0;
  const strokes: Stroke[] = [];

  for (let i = 0; i < input.length; i++) {
    const raw: unknown = input[i];
    if (!isRecord(raw)) throw new InkValidationError("INVALID_INPUT", `Stroke ${i} must be an object`);
    const { id, points } = raw;
    if (typeof id !== "string" || id.length === 0 || id.length > limits.maxIdLength)
      throw new InkValidationError("INVALID_INPUT", `Stroke ${i} needs a non-empty string id`);
    if (seen.has(id)) throw new InkValidationError("INVALID_INPUT", `Duplicate stroke id "${id}"`);
    seen.add(id);
    if (!Array.isArray(points))
      throw new InkValidationError("INVALID_INPUT", `Stroke "${id}" needs a points array`);
    total += points.length;
    if (total > limits.maxPoints)
      throw new InkValidationError("INPUT_LIMIT", `More than ${limits.maxPoints} points`);

    const copy: InkPoint[] = [];
    // Index loop instead of map(): sparse arrays must fail, not produce holes.
    for (let j = 0; j < points.length; j++) {
      const p: unknown = points[j];
      if (!isRecord(p) || !finite(p.x, limits.maxCoordinate) || !finite(p.y, limits.maxCoordinate))
        throw new InkValidationError(
          "INVALID_INPUT",
          `Point ${j} of stroke "${id}" needs finite x and y within ±${limits.maxCoordinate}`,
        );
      const point: { x: number; y: number; t?: number; p?: number } = { x: p.x, y: p.y };
      if (p.t !== undefined) {
        if (!finite(p.t, Number.MAX_SAFE_INTEGER))
          throw new InkValidationError("INVALID_INPUT", `Invalid timestamp in stroke "${id}"`);
        point.t = p.t;
      }
      if (p.p !== undefined) {
        if (!finite(p.p, 1) || p.p < 0)
          throw new InkValidationError("INVALID_INPUT", `Invalid pressure in stroke "${id}"`);
        point.p = p.p;
      }
      copy.push(Object.freeze(point));
    }
    strokes.push(Object.freeze({ id, points: Object.freeze(copy) }));
  }
  return Object.freeze(strokes);
}
