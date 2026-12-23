import type { Stroke } from "../contract/ink.ts";

/**
 * Point features for the recognition model: a port of training/asterink_ml/preprocess.py.
 * Must stay numerically identical to the Python version (checked by test/features.test.ts
 * against a fixture written by training/scripts/make_feature_fixture.py).
 *
 * Scale is the estimated letter height of the whole ink; strokes are resampled by arc
 * length (step in letter heights); features per point:
 *   x, y, dx, dy, stroke_start, stroke_end, log1p(dt_ms) / 5
 */
export const N_FEATURES = 7;

export interface Features {
  /** Row-major (N, 7) float32. */
  readonly data: Float32Array;
  readonly length: number;
  /** Index into the input strokes for every point (source links). */
  readonly strokeOfPoint: Int32Array;
}

type P3 = [number, number, number];

function median(values: number[]): number {
  const v = [...values].sort((a, b) => a - b);
  const m = v.length >> 1;
  return v.length % 2 ? v[m]! : (v[m - 1]! + v[m]!) / 2;
}

export function letterHeight(strokes: readonly P3[][]): number {
  const heights = strokes.map((s) => (s.length ? Math.max(...s.map((p) => p[1])) - Math.min(...s.map((p) => p[1])) : 0));
  const max = Math.max(0, ...heights);
  if (!heights.length || max <= 0) {  // all strokes flat: use the widest stroke, else 1
    const widths = strokes.filter((s) => s.length).map((s) => Math.max(...s.map((p) => p[0])) - Math.min(...s.map((p) => p[0])));
    return (widths.length ? Math.max(...widths) : 1.0) || 1.0;
  }
  const tall = heights.filter((h) => h >= 0.15 * max);
  return tall.length ? median(tall) : max;
}

function interp(x: number, xs: number[], ys: number[]): number {
  if (x <= xs[0]!) return ys[0]!;
  if (x >= xs[xs.length - 1]!) return ys[ys.length - 1]!;
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid]! <= x) lo = mid; else hi = mid;
  }
  const t = (x - xs[lo]!) / (xs[hi]! - xs[lo]!);
  return ys[lo]! + t * (ys[hi]! - ys[lo]!);
}

function resample(stroke: P3[], step: number): P3[] {
  if (stroke.length < 2) return stroke.slice(0, 1);
  const pts: P3[] = [stroke[0]!];
  const seg: number[] = [];
  for (let i = 1; i < stroke.length; i++) {
    const d = Math.hypot(stroke[i]![0] - stroke[i - 1]![0], stroke[i]![1] - stroke[i - 1]![1]);
    if (d > 0) { pts.push(stroke[i]!); seg.push(d); }
  }
  if (pts.length < 2) return pts.slice(0, 1);
  const cum = [0];
  for (const d of seg) cum.push(cum[cum.length - 1]! + d);
  const total = cum[cum.length - 1]!;
  const n = Math.max(2, Math.ceil(total / step) + 1);
  const out: P3[] = [];
  const cols = [0, 1, 2].map((k) => pts.map((p) => p[k]!));
  for (let i = 0; i < n; i++) {
    const target = (total * i) / (n - 1);
    out.push([interp(target, cum, cols[0]!), interp(target, cum, cols[1]!), interp(target, cum, cols[2]!)]);
  }
  return out;
}

export function computeFeatures(strokes: readonly Stroke[], step = 0.15): Features {
  const raw: P3[][] = [];
  const index: number[] = [];
  strokes.forEach((s, i) => {
    if (s.points.length) {
      raw.push(s.points.map((p) => [p.x, p.y, p.t ?? Number.NaN]));
      index.push(i);
    }
  });
  if (!raw.length) return { data: new Float32Array(0), length: 0, strokeOfPoint: new Int32Array(0) };
  const h = letterHeight(raw);
  const all = raw.flat();
  const x0 = Math.min(...all.map((p) => p[0]));
  const y0 = median(all.map((p) => p[1]));
  const pts: P3[] = [];
  const sid: number[] = [];
  raw.forEach((s, k) => {
    const allNaN = s.every((p) => Number.isNaN(p[2]));
    const norm: P3[] = s.map((p) => [(p[0] - x0) / h, (p[1] - y0) / h, allNaN ? 0 : p[2]]);
    for (const p of resample(norm, step)) { pts.push(p); sid.push(index[k]!); }
  });
  const N = pts.length;
  const data = new Float32Array(N * N_FEATURES);
  for (let i = 0; i < N; i++) {
    const p = pts[i]!, prev = pts[i ? i - 1 : 0]!;
    const start = i === 0 || sid[i] !== sid[i - 1];
    const end = i === N - 1 || sid[i] !== sid[i + 1];
    let dt = p[2] - prev[2];
    if (!Number.isFinite(dt)) dt = 0;
    dt = Math.min(Math.max(dt, 0), 60000);
    data.set([p[0], p[1], p[0] - prev[0], p[1] - prev[1], start ? 1 : 0, end ? 1 : 0, Math.log1p(dt) / 5], i * N_FEATURES);
  }
  return { data, length: N, strokeOfPoint: Int32Array.from(sid) };
}
