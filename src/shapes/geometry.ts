/**
 * Plane geometry for shape recognition: resampling, chaining strokes into one path, turning
 * angles, line, ellipse and polygon fits. Pure functions on plain points.
 */

export interface Pt {
  readonly x: number;
  readonly y: number;
}

export const dist = (a: Pt, b: Pt): number => Math.hypot(a.x - b.x, a.y - b.y);
export const sub = (a: Pt, b: Pt): Pt => ({ x: a.x - b.x, y: a.y - b.y });
export const add = (a: Pt, b: Pt): Pt => ({ x: a.x + b.x, y: a.y + b.y });
export const mul = (a: Pt, k: number): Pt => ({ x: a.x * k, y: a.y * k });
export const cross = (a: Pt, b: Pt): number => a.x * b.y - a.y * b.x;
export const dot = (a: Pt, b: Pt): number => a.x * b.x + a.y * b.y;
export const norm = (a: Pt): number => Math.hypot(a.x, a.y);
export const unit = (a: Pt): Pt => {
  const l = norm(a);
  return l > 0 ? { x: a.x / l, y: a.y / l } : { x: 1, y: 0 };
};
export const rotate = (p: Pt, c: Pt, ang: number): Pt => {
  const s = Math.sin(ang), co = Math.cos(ang), dx = p.x - c.x, dy = p.y - c.y;
  return { x: c.x + dx * co - dy * s, y: c.y + dx * s + dy * co };
};
export const mean = (ps: readonly Pt[]): Pt => {
  let x = 0, y = 0;
  for (const p of ps) { x += p.x; y += p.y; }
  return { x: x / Math.max(1, ps.length), y: y / Math.max(1, ps.length) };
};
export const deg = (rad: number): number => (rad * 180) / Math.PI;
export const rad = (d: number): number => (d * Math.PI) / 180;

/** Signed angle from a to b in (-pi, pi]. */
export const turn = (a: Pt, b: Pt): number => Math.atan2(cross(a, b), dot(a, b));

export function pathLength(ps: readonly Pt[], closed = false): number {
  let l = 0;
  for (let i = 1; i < ps.length; i++) l += dist(ps[i - 1]!, ps[i]!);
  if (closed && ps.length > 1) l += dist(ps[ps.length - 1]!, ps[0]!);
  return l;
}

export interface Box { readonly x0: number; readonly y0: number; readonly x1: number; readonly y1: number }
export function bbox(ps: readonly Pt[]): Box {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const p of ps) {
    if (p.x < x0) x0 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.x > x1) x1 = p.x;
    if (p.y > y1) y1 = p.y;
  }
  return { x0, y0, x1, y1 };
}
export const boxDiag = (b: Box): number => Math.hypot(b.x1 - b.x0, b.y1 - b.y0);

/** Points at equal distances along the path (n points; closed: the closing segment counts too). */
export function resample(ps: readonly Pt[], n: number, closed = false): Pt[] {
  if (ps.length === 0) return [];
  const pts = closed ? [...ps, ps[0]!] : [...ps];
  const total = pathLength(pts);
  if (total === 0 || n < 2) return Array.from({ length: Math.max(1, n) }, () => ps[0]!);
  const step = total / (closed ? n : n - 1);
  const out: Pt[] = [pts[0]!];
  let acc = 0;
  let prev = pts[0]!;
  for (let i = 1; i < pts.length && out.length < n; i++) {
    let cur = pts[i]!;
    let d = dist(prev, cur);
    while (acc + d >= step && out.length < n) {
      const t = (step - acc) / d;
      const q = { x: prev.x + t * (cur.x - prev.x), y: prev.y + t * (cur.y - prev.y) };
      out.push(q);
      prev = q;
      d = dist(prev, cur);
      acc = 0;
    }
    acc += d;
    prev = cur;
  }
  while (out.length < n) out.push(pts[pts.length - 1]!);
  return out;
}

/** Points no closer than `step` to each other (drops jitter, keeps the ends). */
export function thin(ps: readonly Pt[], step: number): Pt[] {
  if (ps.length < 2) return [...ps];
  const out: Pt[] = [ps[0]!];
  for (let i = 1; i < ps.length - 1; i++) if (dist(out[out.length - 1]!, ps[i]!) >= step) out.push(ps[i]!);
  const last = ps[ps.length - 1]!;
  if (dist(out[out.length - 1]!, last) > 0 || out.length === 1) out.push(last);
  return out;
}

/** Principal axis: centre, unit direction of the largest spread, and the spreads (std) along and across. */
export function pca(ps: readonly Pt[]): { c: Pt; dir: Pt; major: number; minor: number } {
  const c = mean(ps);
  let sxx = 0, syy = 0, sxy = 0;
  for (const p of ps) {
    const dx = p.x - c.x, dy = p.y - c.y;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  const n = Math.max(1, ps.length);
  sxx /= n; syy /= n; sxy /= n;
  const tr = sxx + syy, det = sxx * syy - sxy * sxy;
  const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
  const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  return { c, dir: { x: Math.cos(ang), y: Math.sin(ang) }, major: Math.sqrt(l1), minor: Math.sqrt(l2) };
}

/** Largest distance of a point from the line through the principal axis, and the extent along it. */
export function lineFit(ps: readonly Pt[]): { a: Pt; b: Pt; maxOff: number; meanOff: number; length: number } {
  const { c, dir } = pca(ps);
  let lo = Infinity, hi = -Infinity, maxOff = 0, sumOff = 0;
  for (const p of ps) {
    const d = sub(p, c);
    const t = dot(d, dir), o = Math.abs(cross(dir, d));
    if (t < lo) lo = t;
    if (t > hi) hi = t;
    if (o > maxOff) maxOff = o;
    sumOff += o;
  }
  return { a: add(c, mul(dir, lo)), b: add(c, mul(dir, hi)), maxOff, meanOff: sumOff / Math.max(1, ps.length), length: hi - lo };
}

export function segDist(p: Pt, a: Pt, b: Pt): number {
  const ab = sub(b, a), l2 = dot(ab, ab);
  if (l2 === 0) return dist(p, a);
  const t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / l2));
  return dist(p, add(a, mul(ab, t)));
}

export function polygonArea(ps: readonly Pt[]): number {
  let a = 0;
  for (let i = 0; i < ps.length; i++) a += cross(ps[i]!, ps[(i + 1) % ps.length]!);
  return a / 2;
}

/** Ellipse: centre, semi-axes rx >= ry, rotation of the rx axis (radians). */
export interface Ellipse { readonly cx: number; readonly cy: number; readonly rx: number; readonly ry: number; readonly rotation: number }

/**
 * Ellipse through points spread evenly along its outline: axes from the second moments
 * (an ellipse sampled along its outline has variance about r^2/2 per axis), then scaled so the
 * median normalised radius is 1. Returns the mean distance of the points to the ellipse too.
 */
export function ellipseFit(ps: readonly Pt[]): { e: Ellipse; meanErr: number } {
  const { c: c0, dir, major, minor } = pca(ps);
  let rx = Math.max(1e-9, major * Math.SQRT2), ry = Math.max(1e-9, minor * Math.SQRT2);
  let cu = 0, cv = 0; // centre offset in the axis frame
  const uv = ps.map((p) => {
    const d = sub(p, c0);
    return { u: dot(d, dir), v: cross(dir, d) };
  });
  // alternating fit: each point's angle on the ellipse, then the axes and centre that fit those angles best
  for (let it = 0; it < 10; it++) {
    let su = 0, sc = 0, sv = 0, ss = 0, du = 0, dv = 0;
    for (const { u, v } of uv) {
      const a = Math.atan2((v - cv) / ry, (u - cu) / rx), co = Math.cos(a), si = Math.sin(a);
      su += (u - cu) * co; sc += co * co; sv += (v - cv) * si; ss += si * si;
      du += u - cu - rx * co; dv += v - cv - ry * si;
    }
    rx = Math.max(1e-9, su / Math.max(sc, 1e-9));
    ry = Math.max(1e-9, sv / Math.max(ss, 1e-9));
    cu += du / uv.length; cv += dv / uv.length;
  }
  let flip = false;
  if (ry > rx) { [rx, ry] = [ry, rx]; flip = true; }
  let err = 0;
  for (const { u, v } of uv) {
    const [x, y] = flip ? [v - cv, u - cu] : [u - cu, v - cv];
    const r = Math.hypot(x / rx, y / ry);
    const ang = Math.atan2(y / ry, x / rx);
    // distance along the ray, scaled by the local radius of the ellipse in that direction
    err += Math.abs(r - 1) * Math.hypot(rx * Math.cos(ang), ry * Math.sin(ang));
  }
  const c = add(c0, add(mul(dir, cu), mul({ x: -dir.y, y: dir.x }, cv)));
  let rotation = Math.atan2(dir.y, dir.x);
  if (flip) rotation += Math.PI / 2;
  return { e: { cx: c.x, cy: c.y, rx, ry, rotation }, meanErr: err / Math.max(1, ps.length) };
}

/** Mean distance of the points to the closed polygon's edges. */
export function polygonErr(ps: readonly Pt[], poly: readonly Pt[]): number {
  let s = 0;
  for (const p of ps) {
    let m = Infinity;
    for (let i = 0; i < poly.length; i++) m = Math.min(m, segDist(p, poly[i]!, poly[(i + 1) % poly.length]!));
    s += m;
  }
  return s / Math.max(1, ps.length);
}

/** Intersection of line (a, da) and line (b, db), or null when (nearly) parallel. */
export function intersect(a: Pt, da: Pt, b: Pt, db: Pt): Pt | null {
  const den = cross(da, db);
  if (Math.abs(den) < 1e-9) return null;
  const t = cross(sub(b, a), db) / den;
  return add(a, mul(da, t));
}

/**
 * Turning angle at every point of a closed or open resampled path, measured between the chords
 * to the points k steps back and k steps ahead (robust against jitter; a sharp corner gives its
 * full angle at any k, a smooth bend an angle proportional to k).
 */
export function turning(ps: readonly Pt[], k: number, closed: boolean): number[] {
  const n = ps.length;
  return ps.map((p, i) => {
    let a = i - k, b = i + k;
    if (closed) { a = (a + n) % n; b = b % n; }
    else { a = Math.max(0, a); b = Math.min(n - 1, b); }
    if (a === i || b === i) return 0;
    return turn(sub(p, ps[a]!), sub(ps[b]!, p));
  });
}

/** Indices of local extremes of |values| above `min`, at least `gap` apart (strongest first, then by index). */
export function peaks(values: readonly number[], min: number, gap: number, closed: boolean): number[] {
  const n = values.length;
  const order = values.map((v, i) => [Math.abs(v), i] as const).filter(([v]) => v >= min).sort((a, b) => b[0] - a[0]);
  const taken: number[] = [];
  const d = (i: number, j: number) => {
    const x = Math.abs(i - j);
    return closed ? Math.min(x, n - x) : x;
  };
  for (const [, i] of order) if (taken.every((j) => d(i, j) > gap)) taken.push(i);
  return taken.sort((a, b) => a - b);
}

export function circularMean(angles: readonly number[]): number {
  let s = 0, c = 0;
  for (const a of angles) { s += Math.sin(a); c += Math.cos(a); }
  return Math.atan2(s, c);
}

/** Douglas-Peucker simplification of an open polyline. */
export function simplify(ps: readonly Pt[], tol: number): Pt[] {
  if (ps.length <= 2) return [...ps];
  const keep = new Uint8Array(ps.length);
  keep[0] = 1; keep[ps.length - 1] = 1;
  const stack: [number, number][] = [[0, ps.length - 1]];
  while (stack.length) {
    const [a, b] = stack.pop()!;
    let best = -1, bd = tol;
    for (let i = a + 1; i < b; i++) {
      const d = segDist(ps[i]!, ps[a]!, ps[b]!);
      if (d > bd) { bd = d; best = i; }
    }
    if (best >= 0) { keep[best] = 1; stack.push([a, best], [best, b]); }
  }
  return ps.filter((_, i) => keep[i]);
}

/** Round to 2 decimals for output. */
export const r2 = (v: number): number => Math.round(v * 100) / 100;
export const rp = (p: Pt): Pt => ({ x: r2(p.x), y: r2(p.y) });
