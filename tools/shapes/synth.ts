/**
 * Synthetic hand-drawn 2D shapes for testing the shape recognizer (src/shapes). Each sample is a
 * clean shape, placed with a random size, position and rotation, then made "hand-drawn": a smooth
 * wobble along the outline, small jitter, rounded corners, a gap or overshoot where a loop closes,
 * a random start point and direction, and sometimes split into several strokes.
 *
 * Synthetic ink checks the geometry; it does not replace measuring on real drawings
 * (docs/plan-shape-recognition.md).
 */
import type { Stroke } from "../../src/contract/ink.ts";
import type { Shape2D } from "../../src/shapes/catalog.ts";

type P = { x: number; y: number };
export type Rng = () => number;

export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const U = (r: Rng, a: number, b: number) => a + (b - a) * r();
export const pick = <T>(r: Rng, xs: readonly T[]): T => xs[Math.floor(r() * xs.length)]!;
const d2 = (a: P, b: P) => Math.hypot(a.x - b.x, a.y - b.y);
const lerp = (a: P, b: P, t: number): P => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
const rot = (p: P, a: number): P => ({ x: p.x * Math.cos(a) - p.y * Math.sin(a), y: p.x * Math.sin(a) + p.y * Math.cos(a) });

/** Dense points along a polyline (closed: back to the start). */
export function densify(ps: P[], step: number, closed = false): P[] {
  const pts = closed ? [...ps, ps[0]!] : ps;
  const out: P[] = [];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1]!, b = pts[i]!;
    const n = Math.max(1, Math.ceil(d2(a, b) / step));
    for (let k = 0; k < n; k++) out.push(lerp(a, b, k / n));
  }
  if (!closed) out.push(pts[pts.length - 1]!);
  return out;
}

/** Wobble (smooth offsets along the normal), jitter, and corner rounding (moving average). */
export function handDrawn(ps: P[], size: number, r: Rng, closed: boolean): P[] {
  const n = ps.length;
  if (n < 3) return ps;
  let len = 0;
  for (let i = 1; i < n; i++) len += d2(ps[i - 1]!, ps[i]!);
  const amp = Math.min(size, len) * U(r, 0.004, 0.018);
  const waves = [0, 1, 2].map(() => ({ f: U(r, 1, 4), ph: U(r, 0, 2 * Math.PI), a: U(r, 0.3, 1) }));
  const out = ps.map((p, i) => {
    const a = ps[Math.max(0, i - 1)]!, b = ps[Math.min(n - 1, i + 1)]!;
    const t = { x: b.x - a.x, y: b.y - a.y }, l = Math.hypot(t.x, t.y) || 1;
    const nx = -t.y / l, ny = t.x / l, s = i / n;
    const off = amp * waves.reduce((acc, w) => acc + w.a * Math.sin(2 * Math.PI * w.f * s + w.ph), 0) / 2;
    const j = size * 0.0025;
    return { x: p.x + nx * off + U(r, -j, j), y: p.y + ny * off + U(r, -j, j) };
  });
  const w = Math.floor(U(r, 0, 3));
  if (!w) return out;
  return out.map((_, i) => {
    let x = 0, y = 0, c = 0;
    for (let k = -w; k <= w; k++) {
      const q = closed ? out[(i + k + n) % n]! : out[Math.max(0, Math.min(n - 1, i + k))]!;
      x += q.x; y += q.y; c++;
    }
    return { x: x / c, y: y / c };
  });
}

interface Placement { size: number; c: P; a: number }
const place = (r: Rng, a = 0): Placement => ({ size: U(r, 60, 400), c: { x: U(r, 200, 800), y: U(r, 200, 800) }, a });
/** Unit shape (about -1..1) to screen. */
const toScreen = (ps: P[], pl: Placement): P[] => ps.map((p) => {
  const q = rot(p, pl.a);
  return { x: pl.c.x + (q.x * pl.size) / 2, y: pl.c.y + (q.y * pl.size) / 2 };
});

/** A closed outline as strokes: random start, direction, closing gap/overshoot, sometimes split. */
function closedStrokes(outline: P[], corners: number[], size: number, r: Rng): P[][] {
  const step = size / 70;
  let pts = densify(outline, step, true);
  // map corner indices to dense indices
  const cum: number[] = [0];
  for (let i = 1; i <= outline.length; i++) cum.push(cum[i - 1]! + Math.max(1, Math.ceil(d2(outline[i - 1]!, outline[i % outline.length]!) / step)));
  const cornerIdx = corners.map((c) => cum[c]!);
  const n = pts.length;
  const startAtCorner = corners.length && r() < 0.6;
  const s = startAtCorner ? pick(r, cornerIdx) : Math.floor(r() * n);
  pts = [...pts.slice(s), ...pts.slice(0, s)];
  const shifted = cornerIdx.map((c) => (c - s + n) % n).filter((c) => c > 0).sort((a, b) => a - b);
  // closing: overshoot (repeat the start) or leave a gap
  const close = U(r, -0.06, 0.08);
  if (close > 0) pts = [...pts, ...pts.slice(0, Math.floor(close * n))];
  else pts = pts.slice(0, Math.max(3, Math.floor(n * (1 + close))));
  if (r() < 0.5) pts.reverse();
  pts = handDrawn(pts, size, r, false);
  // split into strokes at corners (or anywhere)
  const parts = r() < 0.65 ? 1 : Math.floor(U(r, 2, 5));
  if (parts === 1) return [pts];
  const cuts = (shifted.length >= parts - 1 ? shifted : Array.from({ length: parts - 1 }, (_, i) => Math.floor(((i + 1) * n) / parts)))
    .slice(0, parts - 1).sort((a, b) => a - b).map((c) => Math.min(pts.length - 2, c));
  const out: P[][] = [];
  let a = 0;
  for (const c of [...cuts, pts.length - 1]) {
    if (c - a < 2) continue;
    const seg = pts.slice(a, c + 1);
    out.push(r() < 0.3 ? seg.reverse() : seg);
    a = c;
  }
  return out.length ? out : [pts];
}

const ngon = (n: number, phase = 0, jit = 0, r?: Rng): P[] =>
  Array.from({ length: n }, (_, i) => {
    const a = phase + (2 * Math.PI * i) / n, rr = 1 + (r ? U(r, -jit, jit) : 0);
    return { x: Math.cos(a) * rr, y: Math.sin(a) * rr };
  });

function ellipsePts(rx: number, ry: number, k = 64): P[] {
  return Array.from({ length: k }, (_, i) => ({ x: rx * Math.cos((2 * Math.PI * i) / k), y: ry * Math.sin((2 * Math.PI * i) / k) }));
}

function polyShape(v: P[], r: Rng, pl: Placement): P[][] {
  return closedStrokes(toScreen(v, pl), v.map((_, i) => i), pl.size, r);
}

export function segment(a: P, b: P, size: number, r: Rng, bow = 0): P[] {
  const n = Math.max(4, Math.ceil(d2(a, b) / (size / 70)));
  const t = { x: b.x - a.x, y: b.y - a.y }, l = Math.hypot(t.x, t.y) || 1;
  const pts = Array.from({ length: n + 1 }, (_, i) => {
    const s = i / n, p = lerp(a, b, s), o = bow * l * Math.sin(Math.PI * s);
    return { x: p.x - (t.y / l) * o, y: p.y + (t.x / l) * o };
  });
  return handDrawn(pts, size, r, false);
}

function arrowStrokes(r: Rng, dashed: boolean): P[][] {
  const pl = place(r, U(r, 0, 2 * Math.PI));
  const L = pl.size;
  const a = { x: -L / 2, y: 0 }, b = { x: L / 2, y: 0 };
  const curved = !dashed && r() < 0.2 ? U(r, -0.15, 0.15) : 0;
  const hl = L * U(r, 0.12, 0.3), wa = (U(r, 22, 42) * Math.PI) / 180;
  const T = (p: P) => { const q = rot(p, pl.a); return { x: pl.c.x + q.x, y: pl.c.y + q.y }; };
  // direction at the tip (a bowed shaft arrives at an angle)
  const tipDir = Math.atan2(-curved * Math.PI, 1);
  const back = (tip: P, dir: number) => [
    { x: tip.x - hl * Math.cos(dir - wa), y: tip.y - hl * Math.sin(dir - wa) },
    { x: tip.x - hl * Math.cos(dir + wa), y: tip.y - hl * Math.sin(dir + wa) },
  ];
  const [w1, w2] = back(b, tipDir);
  const out: P[][] = [];
  if (dashed) {
    const k = Math.floor(U(r, 4, 9)), frac = U(r, 0.4, 0.7);
    for (let i = 0; i < k; i++) {
      const s0 = i / k, s1 = (i + frac) / k;
      out.push(segment(T(lerp(a, b, s0)), T(lerp(a, b, s1)), L, r));
    }
  } else out.push(segment(T(a), T(b), L, r, curved));
  const variant = r();
  if (variant < 0.45 || dashed) out.push(handDrawn(densify([T(w1!), T(b), T(w2!)], L / 70), L, r, false));
  else if (variant < 0.75) { out.push(segment(T(b), T(w1!), L, r)); out.push(segment(T(w2!), T(b), L, r)); }
  else { // shaft and first wing in one stroke
    const s = out.pop()!;
    out.push([...s, ...densify([T(b), T(w1!)], L / 70).slice(1)]);
    out.push(segment(T(b), T(w2!), L, r));
  }
  if (!dashed && r() < 0.12) { // head at the tail too
    const [v1, v2] = back(a, Math.PI);
    out.push(handDrawn(densify([T(v1!), T(a), T(v2!)], L / 70), L, r, false));
  }
  return out;
}

/** Strokes of one synthetic drawing of `kind`. */
export function synth(kind: Shape2D, r: Rng): Stroke[] {
  const smallRot = () => (r() < 0.5 ? 0 : U(r, -0.14, 0.14));
  let strokes: P[][];
  switch (kind) {
    case "line": {
      const pl = place(r, U(r, 0, Math.PI));
      strokes = [segment(toScreen([{ x: -1, y: 0 }], pl)[0]!, toScreen([{ x: 1, y: 0 }], pl)[0]!, pl.size, r, U(r, -0.02, 0.02))];
      break;
    }
    case "dashed_line": {
      const pl = place(r, U(r, 0, Math.PI));
      const k = Math.floor(U(r, 4, 10)), frac = U(r, 0.35, 0.75), bow = r() < 0.3 ? U(r, -0.3, 0.3) : 0;
      const at = (s: number) => toScreen([{ x: -1 + 2 * s, y: bow * Math.sin(Math.PI * s) }], pl)[0]!;
      strokes = Array.from({ length: k }, (_, i) => {
        const pts = Array.from({ length: 6 }, (_, j) => at((i + (frac * j) / 5) / k));
        return handDrawn(densify(pts, pl.size / 70), pl.size, r, false);
      });
      break;
    }
    case "arrow": strokes = arrowStrokes(r, false); break;
    case "dashed_arrow": strokes = arrowStrokes(r, true); break;
    case "dot": {
      const s = U(r, 6, 30), c = { x: U(r, 200, 800), y: U(r, 200, 800) };
      if (s <= 12 && r() < 0.5) { strokes = closedStrokes(ellipsePts(s / 2, s / 2, 16).map((p) => ({ x: p.x + c.x, y: p.y + c.y })), [], s, r); break; }
      const pts: P[] = [];
      for (let i = 0; i < 60; i++) { const a = i * 2.4, rr = (s / 2) * Math.sqrt((i % 12) / 12); pts.push({ x: c.x + rr * Math.cos(a), y: c.y + rr * Math.sin(a) }); }
      strokes = [densify(pts, s / 30)];
      break;
    }
    case "circle": case "ellipse": {
      const pl = place(r, U(r, 0, Math.PI));
      const q = kind === "circle" ? U(r, 0.9, 1) : U(r, 0.35, 0.7);
      strokes = closedStrokes(toScreen(ellipsePts(1, q), pl), [], pl.size, r);
      if (kind === "circle" && strokes.length === 1 && r() < 0.15) strokes = [[...strokes[0]!, ...strokes[0]!.slice(1)]]; // drawn round twice
      break;
    }
    case "triangle": {
      let a: number[];
      do a = [U(r, 0, 6.28), U(r, 0, 6.28), U(r, 0, 6.28)].sort((x, y) => x - y);
      while (a[1]! - a[0]! < 1.2 || a[2]! - a[1]! < 1.2 || a[0]! + 6.283 - a[2]! < 1.2);
      strokes = polyShape(a.map((t) => ({ x: Math.cos(t), y: Math.sin(t) })), r, place(r));
      break;
    }
    case "square": strokes = polyShape([{ x: -1, y: -1 }, { x: 1, y: -1 }, { x: 1, y: 1 }, { x: -1, y: 1 }].map((p) => ({ x: p.x * 0.7, y: p.y * 0.7 })), r, place(r, smallRot())); break;
    case "rectangle": {
      const q = U(r, 0.3, 0.72);
      strokes = polyShape([{ x: -1, y: -q }, { x: 1, y: -q }, { x: 1, y: q }, { x: -1, y: q }], r, place(r, smallRot() + (r() < 0.5 ? Math.PI / 2 : 0)));
      break;
    }
    case "rhombus": {
      const q = U(r, 0.4, 0.72);
      strokes = polyShape([{ x: 0, y: -1 }, { x: q, y: 0 }, { x: 0, y: 1 }, { x: -q, y: 0 }], r, place(r, smallRot() + (r() < 0.5 ? Math.PI / 2 : 0)));
      break;
    }
    case "parallelogram": {
      const s = U(r, 0.3, 0.6) * (r() < 0.5 ? 1 : -1), h = U(r, 0.45, 0.85);
      strokes = polyShape([{ x: -1, y: -h / 2 }, { x: 1, y: -h / 2 }, { x: 1 + s, y: h / 2 }, { x: -1 + s, y: h / 2 }].map((p) => ({ x: p.x - s / 2, y: p.y })), r, place(r, smallRot()));
      break;
    }
    case "trapezium": {
      const t = U(r, 0.3, 0.65), h = U(r, 0.5, 0.9), right = r() < 0.3;
      const x0 = right ? -1 : -t;
      strokes = polyShape([{ x: -1, y: h / 2 }, { x: 1, y: h / 2 }, { x: x0 + 2 * t, y: -h / 2 }, { x: x0, y: -h / 2 }], r, place(r, smallRot() + (r() < 0.2 ? Math.PI : 0)));
      break;
    }
    case "quadrilateral": {
      let v: P[];
      const ang = (a: P, b: P, c: P, d: P) => {
        const x = Math.abs(Math.atan2((b.x - a.x) * (c.y - d.y) - (b.y - a.y) * (c.x - d.x), (b.x - a.x) * (c.x - d.x) + (b.y - a.y) * (c.y - d.y))) * 180 / Math.PI;
        return Math.min(x, 180 - x);
      };
      do v = [0, 1, 2, 3].map((k) => { const a = (k * Math.PI) / 2 + U(r, -0.45, 0.45), rr = U(r, 0.5, 1); return { x: rr * Math.cos(a), y: rr * Math.sin(a) }; });
      while (ang(v[0]!, v[1]!, v[2]!, v[3]!) < 16 || ang(v[1]!, v[2]!, v[3]!, v[0]!) < 16 || v.some((p, i) => {
        // no corner flatter than 145 degrees: that is a triangle to anyone
        const a = v[(i + 3) % 4]!, b = v[(i + 1) % 4]!;
        const u = { x: a.x - p.x, y: a.y - p.y }, w = { x: b.x - p.x, y: b.y - p.y };
        return Math.acos((u.x * w.x + u.y * w.y) / Math.hypot(u.x, u.y) / Math.hypot(w.x, w.y)) > (145 * Math.PI) / 180;
      }));
      strokes = polyShape(v, r, place(r, U(r, 0, 6.28)));
      break;
    }
    case "pentagon": strokes = polyShape(ngon(5, U(r, 0, 6.28), 0.05, r), r, place(r)); break;
    case "hexagon": strokes = polyShape(ngon(6, U(r, 0, 6.28), 0.05, r), r, place(r)); break;
    case "octagon": strokes = polyShape(ngon(8, U(r, 0, 6.28), 0.04, r), r, place(r)); break;
    case "polygon": {
      const L = [{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 2, y: 1 }, { x: 1, y: 1 }, { x: 1, y: 2 }, { x: 0, y: 2 }].map((p) => ({ x: p.x - 1, y: p.y - 1 }));
      strokes = polyShape(r() < 0.5 ? L : ngon(7, U(r, 0, 6.28), 0.04, r), r, place(r, smallRot()));
      break;
    }
    case "heart": {
      const pts: P[] = [];
      const k = 64;
      for (let i = 0; i < k; i++) {
        const t = (2 * Math.PI * i) / k;
        pts.push({ x: (16 * Math.sin(t) ** 3) / 16, y: -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 16 });
      }
      const pl = place(r, smallRot());
      const sx = U(r, 0.85, 1.1);
      const sc = toScreen(pts.map((p) => ({ x: p.x * sx, y: p.y })), pl);
      strokes = closedStrokes(sc, [0, k / 2], pl.size, r);
      break;
    }
    case "star": {
      const phase = -Math.PI / 2 + U(r, -0.3, 0.3);
      const tips = ngon(5, phase);
      const pl = place(r);
      if (r() < 0.5) strokes = closedStrokes(toScreen([0, 2, 4, 1, 3].map((i) => tips[i]!), pl), [0, 1, 2, 3, 4], pl.size, r);
      else {
        const inner = U(r, 0.36, 0.5);
        const v = Array.from({ length: 10 }, (_, i) => { const a = phase + (i * Math.PI) / 5, rr = i % 2 ? inner : 1; return { x: rr * Math.cos(a), y: rr * Math.sin(a) }; });
        strokes = polyShape(v, r, pl);
      }
      break;
    }
    case "cloud": {
      const n = Math.floor(U(r, 5, 9)), q = U(r, 0.5, 0.8), pts: P[] = [], corners: number[] = [];
      for (let i = 0; i < n; i++) {
        const A = { x: Math.cos((2 * Math.PI * i) / n), y: q * Math.sin((2 * Math.PI * i) / n) };
        const B = { x: Math.cos((2 * Math.PI * (i + 1)) / n), y: q * Math.sin((2 * Math.PI * (i + 1)) / n) };
        const m = lerp(A, B, 0.5), ch = d2(A, B), a = { x: (B.x - A.x) / ch, y: (B.y - A.y) / ch };
        let o = { x: -a.y, y: a.x };
        if (o.x * m.x + o.y * m.y < 0) o = { x: -o.x, y: -o.y };
        const bulge = U(r, 0.6, 0.95);
        corners.push(pts.length);
        for (let k = 0; k < 10; k++) {
          const s = k / 10;
          pts.push({ x: m.x - a.x * (ch / 2) * Math.cos(Math.PI * s) + o.x * (ch / 2) * bulge * Math.sin(Math.PI * s),
            y: m.y - a.y * (ch / 2) * Math.cos(Math.PI * s) + o.y * (ch / 2) * bulge * Math.sin(Math.PI * s) });
        }
      }
      const pl = place(r, smallRot());
      strokes = closedStrokes(toScreen(pts.map((p) => ({ x: p.x * 0.8, y: p.y * 0.8 })), pl), corners, pl.size, r);
      break;
    }
    case "speech_bubble": {
      const q = U(r, 0.5, 0.8), th = U(r, 0, 2 * Math.PI), w = U(r, 0.18, 0.3), len = U(r, 0.35, 0.6), skew = U(r, -0.4, 0.4);
      const pts: P[] = [];
      for (let i = 0; i <= 48; i++) { const a = th + w + ((2 * Math.PI - 2 * w) * i) / 48; pts.push({ x: 0.75 * Math.cos(a), y: 0.75 * q * Math.sin(a) }); }
      const ta = th + skew * w;
      pts.push({ x: 0.75 * (1 + len) * Math.cos(ta), y: 0.75 * q * (1 + len) * Math.sin(ta) });
      const pl = place(r);
      strokes = closedStrokes(toScreen(pts, pl), [0, 48, 49], pl.size, r);
      break;
    }
  }
  let t = 0;
  return strokes.filter((s) => s.length).map((s, i) => ({ id: `s${i}`, points: s.map((p) => ({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10, t: (t += 8) })) }));
}
