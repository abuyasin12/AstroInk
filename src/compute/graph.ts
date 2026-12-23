import type { MathJson } from "../output/mathjson.ts";
import { compile, type Plot } from "./plot.ts";

/**
 * Drawing a graph of a formula (its `plot` from `plotOf`): the curves, the shaded region and the answers of an
 * equation, in the coordinates of the graph, and as an SVG drawing. No dependencies, so it also runs as a browser
 * module (/lib/compute/graph.js), next to /lib/compute/plot.js.
 */

/** The part of the plane shown. */
export interface View { readonly xmin: number; readonly xmax: number; readonly ymin: number; readonly ymax: number }
/** A point of the graph (graph coordinates, y up). */
export interface Pt { readonly x: number; readonly y: number }

/** What to draw, in graph coordinates. */
export interface Graph {
  /** Curves: each a polyline; a curve breaks where the formula is undefined or jumps (an asymptote). Of an equation:
   *  the left side first, then the right side (`sides`). */
  readonly curves: readonly (readonly Pt[])[];
  /** Of an equation: which side each curve belongs to (0 left, 1 right). */
  readonly sides?: readonly (0 | 1)[];
  /** The border of a region drawn dashed (< and >: the border is not part of it). */
  readonly dashed?: boolean;
  /** A region: rectangles (cells of the grid) where the inequality holds. */
  readonly region?: readonly { readonly x0: number; readonly x1: number; readonly y0: number; readonly y1: number }[];
  /** The answers of an equation: where the two sides meet (sorted by x). */
  readonly solutions?: readonly Pt[];
}

/** A slider's starting value: 1 for every parameter (a·x² + b shows as x² + 1). */
export function startValues(plot: Plot): Record<string, number> {
  return Object.fromEntries(plot.parameters.map((p) => [p, 1]));
}

/** The standard view: -10 to 10 horizontally, with the vertical range fitting the shape `width`×`height` (equal units). */
export function standardView(width = 400, height = 300, half = 10): View {
  const h = (half * height) / width;
  return { xmin: -half, xmax: half, ymin: -h, ymax: h };
}

/** Zoom around a point (factor < 1 zooms in). */
export function zoom(v: View, factor: number, at: Pt = { x: (v.xmin + v.xmax) / 2, y: (v.ymin + v.ymax) / 2 }): View {
  return { xmin: at.x + (v.xmin - at.x) * factor, xmax: at.x + (v.xmax - at.x) * factor, ymin: at.y + (v.ymin - at.y) * factor, ymax: at.y + (v.ymax - at.y) * factor };
}

/** Move the view by (dx, dy) in graph units. */
export function pan(v: View, dx: number, dy: number): View {
  return { xmin: v.xmin + dx, xmax: v.xmax + dx, ymin: v.ymin + dy, ymax: v.ymax + dy };
}

type F1 = (x: number) => number;
type F2 = (x: number, y: number) => number;

const of1 = (e: MathJson, variable: string, values: Readonly<Record<string, number>>): F1 => {
  const f = compile(e), v: Record<string, number> = { ...values };
  return (x) => { v[variable] = x; return f(v); };
};
const of2 = (e: MathJson, values: Readonly<Record<string, number>>): F2 => {
  const f = compile(e), v: Record<string, number> = { ...values };
  return (x, y) => { v.x = x; v.y = y; return f(v); };
};

/**
 * The graph of `plot` in `view`, with `values` for its parameters; `width`×`height` is the drawing size in pixels
 * (it sets how finely the formula is sampled). Throws only for a plot `compile` cannot compute.
 */
export function graphOf(plot: Plot, values: Readonly<Record<string, number>>, view: View, width = 400, height = 300): Graph {
  const vals = { ...startValues(plot), ...values };
  switch (plot.kind) {
    case "function":
      return { curves: curve(of1(plot.expr, plot.variable, vals), view, width) };
    case "implicit":
      return { curves: contour(of2(plot.zero, vals), view, width, height) };
    case "region": {
      const f = of2(plot.zero, vals), less = plot.relation === "Less" || plot.relation === "LessEqual";
      return {
        curves: contour(f, view, width, height),
        dashed: plot.relation === "Less" || plot.relation === "Greater",
        region: cells(less ? (x, y) => f(x, y) < 0 : (x, y) => f(x, y) > 0, view, width, height),
      };
    }
    case "equation": {
      const l = of1(plot.left, plot.variable, vals), r = of1(plot.right, plot.variable, vals);
      const cl = curve(l, view, width), cr = curve(r, view, width);
      return {
        curves: [...cl, ...cr],
        sides: [...cl.map(() => 0 as const), ...cr.map(() => 1 as const)],
        solutions: meets(l, r, view, width),
      };
    }
  }
}

/* ------------------------------------------------------------------ y = f(x) */

/** A function as polylines over the view: one sample per pixel, finer where it is steep; broken at gaps and jumps. */
function curve(f: F1, v: View, width: number): Pt[][] {
  const n = Math.max(50, Math.round(width)), dx = (v.xmax - v.xmin) / n, H = v.ymax - v.ymin;
  const out: Pt[][] = [];
  let line: Pt[] = [];
  const end = () => { if (line.length > 1) out.push(line); line = []; };
  const ok = (y: number) => Number.isFinite(y);
  // far outside the view a value is clamped, so lines still leave the edge at the right angle
  const clamp = (y: number) => Math.max(v.ymin - 4 * H, Math.min(v.ymax + 4 * H, y));
  let px = v.xmin, py = f(px);
  if (ok(py)) line.push({ x: px, y: clamp(py) });
  for (let i = 1; i <= n; i++) {
    const x = v.xmin + i * dx, y = f(x);
    if (!ok(y)) { if (ok(py)) edge(f, px, x, line, clamp); end(); px = x; py = y; continue; }
    if (!ok(py)) { const e: Pt[] = []; edge(f, x, px, e, clamp); line.push(...e.reverse()); }
    else if (Math.abs(y - py) > H / 4) {
      // steep: refine; a jump across the view (1/x at 0, tan) is a break, not a line
      const fine = refine(f, px, py, x, y, H, 0);
      if (fine === null) { end(); }
      else for (const q of fine) line.push({ x: q.x, y: clamp(q.y) });
    }
    line.push({ x, y: clamp(y) });
    px = x; py = y;
  }
  end();
  return out.map((c) => offView(c, v)).filter((c) => c.length > 1);
}

/** Runs of points beyond the same edge (above or below the view) shortened to their two ends: they are not seen. */
function offView(c: Pt[], v: View): Pt[] {
  const side = (p: Pt) => (p.y > v.ymax ? 1 : p.y < v.ymin ? -1 : 0);
  return c.filter((p, i) => {
    const s = side(p);
    return s === 0 || i === 0 || i === c.length - 1 || side(c[i - 1]!) !== s || side(c[i + 1]!) !== s;
  });
}

/** Points between (x0,y0) and (x1,y1) where a curve is steep; null when it jumps (an asymptote). */
function refine(f: F1, x0: number, y0: number, x1: number, y1: number, H: number, depth: number): Pt[] | null {
  if (Math.abs(y1 - y0) <= H / 4) return [];
  const xm = (x0 + x1) / 2, ym = f(xm);
  if (!Number.isFinite(ym)) return null;
  if (depth >= 10) {
    // still a big step on a tiny interval: a jump when the middle is not between the ends
    return (ym - y0) * (y1 - ym) < 0 || Math.abs(y1 - y0) > 2 * H ? null : [];
  }
  const a = refine(f, x0, y0, xm, ym, H, depth + 1);
  if (a === null) return null;
  const b = refine(f, xm, ym, x1, y1, H, depth + 1);
  if (b === null) return null;
  return [...a, { x: xm, y: ym }, ...b];
}

/** Where a function stops existing between a (defined) and b (not): the last defined point, found by halving
 *  (√x ends at 0). */
function edge(f: F1, a: number, b: number, line: Pt[], clamp: (y: number) => number): void {
  for (let k = 0; k < 30; k++) { const m = (a + b) / 2; if (Number.isFinite(f(m))) a = m; else b = m; }
  const y = f(a);
  if (Number.isFinite(y)) line.push({ x: a, y: clamp(y) });
}

/* ------------------------------------------------------------------ f(x, y) = 0 */

/** Grid for curves and regions: a cell of about `px` pixels. */
const grid = (v: View, width: number, height: number, px: number) => {
  const nx = Math.max(20, Math.round(width / px)), ny = Math.max(15, Math.round(height / px));
  return { nx, ny, dx: (v.xmax - v.xmin) / nx, dy: (v.ymax - v.ymin) / ny };
};

/** The curve f = 0 (marching squares): short segments, joined into polylines where they meet. */
function contour(f: F2, v: View, width: number, height: number): Pt[][] {
  const { nx, ny, dx, dy } = grid(v, width, height, 3);
  const z: number[][] = [];
  for (let i = 0; i <= nx; i++) { const c: number[] = []; for (let j = 0; j <= ny; j++) c.push(f(v.xmin + i * dx, v.ymin + j * dy)); z.push(c); }
  const segs: [Pt, Pt][] = [];
  const at = (i0: number, j0: number, i1: number, j1: number): Pt => {
    const a = z[i0]![j0]!, b = z[i1]![j1]!, t = a / (a - b);
    return { x: v.xmin + (i0 + (i1 - i0) * t) * dx, y: v.ymin + (j0 + (j1 - j0) * t) * dy };
  };
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const c = [z[i]![j]!, z[i + 1]![j]!, z[i + 1]![j + 1]!, z[i]![j + 1]!];
    if (!c.every(Number.isFinite)) continue;
    const s = c.map((q) => q > 0);
    if (s.every((q) => q === s[0])) continue;
    // where each side of the cell crosses zero (bottom, right, top, left)
    const cross: Pt[] = [];
    if (s[0] !== s[1]) cross.push(at(i, j, i + 1, j));
    if (s[1] !== s[2]) cross.push(at(i + 1, j, i + 1, j + 1));
    if (s[2] !== s[3]) cross.push(at(i + 1, j + 1, i, j + 1));
    if (s[3] !== s[0]) cross.push(at(i, j + 1, i, j));
    // a sign change is a curve only where f is small in between, not at a pole (1/(x-y): no line at x = y)
    const mid = f(v.xmin + (i + 0.5) * dx, v.ymin + (j + 0.5) * dy);
    if (!Number.isFinite(mid) || Math.abs(mid) > 4 * Math.max(...c.map(Math.abs))) continue;
    if (cross.length === 2) segs.push([cross[0]!, cross[1]!]);
    else if (cross.length === 4) {
      // a saddle: pair the crossings by the sign in the middle
      if ((mid > 0) === s[0]) { segs.push([cross[0]!, cross[1]!], [cross[2]!, cross[3]!]); }
      else { segs.push([cross[0]!, cross[3]!], [cross[1]!, cross[2]!]); }
    }
  }
  return join(segs, Math.min(dx, dy) * 1e-6);
}

/** Segments joined into polylines (ends that coincide). */
function join(segs: [Pt, Pt][], eps: number): Pt[][] {
  const key = (p: Pt) => `${Math.round(p.x / eps)},${Math.round(p.y / eps)}`;
  const ends = new Map<string, number[]>();
  segs.forEach(([a, b], k) => { for (const p of [a, b]) { const q = key(p); if (!ends.has(q)) ends.set(q, []); ends.get(q)!.push(k); } });
  const used = new Set<number>(), out: Pt[][] = [];
  const next = (p: Pt) => (ends.get(key(p)) || []).find((k) => !used.has(k));
  for (let k = 0; k < segs.length; k++) {
    if (used.has(k)) continue;
    used.add(k);
    const line: Pt[] = [segs[k]![0], segs[k]![1]];
    for (const forward of [true, false]) {
      for (;;) {
        const p = forward ? line[line.length - 1]! : line[0]!, n = next(p);
        if (n === undefined) break;
        used.add(n);
        const [a, b] = segs[n]!, q = key(a) === key(p) ? b : a;
        if (forward) line.push(q); else line.unshift(q);
      }
    }
    out.push(line);
  }
  return out;
}

/** The cells where `inside` holds (at their middle), merged per row into strips. */
function cells(inside: (x: number, y: number) => boolean, v: View, width: number, height: number) {
  const { nx, ny, dx, dy } = grid(v, width, height, 4);
  const out: { x0: number; x1: number; y0: number; y1: number }[] = [];
  for (let j = 0; j < ny; j++) {
    const y = v.ymin + (j + 0.5) * dy;
    let start = -1;
    for (let i = 0; i <= nx; i++) {
      const on = i < nx && inside(v.xmin + (i + 0.5) * dx, y);
      if (on && start < 0) start = i;
      if (!on && start >= 0) { out.push({ x0: v.xmin + start * dx, x1: v.xmin + i * dx, y0: v.ymin + j * dy, y1: v.ymin + (j + 1) * dy }); start = -1; }
    }
  }
  return out;
}

/* ------------------------------------------------------------------ equations */

/** Where l(x) = r(x) in the view: sign changes of l - r, halved down; not at a jump (1/x = 0 has no answer). */
function meets(l: F1, r: F1, v: View, width: number): Pt[] {
  const d = (x: number) => l(x) - r(x), n = Math.max(200, Math.round(width * 2)), dx = (v.xmax - v.xmin) / n;
  const out: Pt[] = [];
  const near = (x: number) => out.some((p) => Math.abs(p.x - x) < dx);
  let px = v.xmin, pd = d(px);
  for (let i = 1; i <= n; i++) {
    const x = v.xmin + i * dx, dd = d(x);
    if (Number.isFinite(pd) && Number.isFinite(dd)) {
      if (pd === 0) { if (!near(px)) out.push({ x: px, y: l(px) }); }
      else if (pd * dd < 0) {
        let a = px, b = x, fa = pd;
        for (let k = 0; k < 60; k++) { const m = (a + b) / 2, fm = d(m); if (!Number.isFinite(fm)) break; if (fa * fm <= 0) b = m; else { a = m; fa = fm; } }
        const m = (a + b) / 2, scale = Math.max(1, Math.abs(l(m)), Math.abs(r(m)));
        if (Math.abs(d(m)) < 1e-6 * scale && !near(m)) out.push({ x: m, y: l(m) });
      }
    }
    px = x; pd = dd;
  }
  // touching points: |l - r| at a local minimum, about zero (x² = 0, (x-2)² = 0)
  for (let i = 1; i < n; i++) {
    const x = v.xmin + i * dx, a = Math.abs(d(x - dx)), b = Math.abs(d(x)), c = Math.abs(d(x + dx));
    if (!(b <= a && b <= c) || near(x)) continue;
    let lo = x - dx, hi = x + dx;
    for (let k = 0; k < 60; k++) {
      const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
      if (Math.abs(d(m1)) < Math.abs(d(m2))) hi = m2; else lo = m1;
    }
    const m = (lo + hi) / 2, scale = Math.max(1, Math.abs(l(m)), Math.abs(r(m)));
    if (Math.abs(d(m)) < 1e-7 * scale) out.push({ x: m, y: l(m) });
  }
  return out.sort((p, q) => p.x - q.x).map((p) => ({ x: tidy(p.x), y: tidy(p.y) }));
}

/** Rounding noise away: 1.9999999998 is 2. */
function tidy(x: number): number {
  const r = Math.round(x * 1e6) / 1e6;
  return Object.is(r, -0) ? 0 : r;
}

/* ------------------------------------------------------------------ drawing */

/** A number as on the axis: 0,5 (Dutch decimal comma), 2, -1,5. */
export function numberNl(x: number, digits = 4): string {
  const r = Number(x.toFixed(digits));
  return String(Object.is(r, -0) ? 0 : r).replace(".", ",");
}

/** A good step between ticks for a span: 1, 2 or 5 times a power of ten, about `want` ticks. */
function tickStep(span: number, want: number): number {
  const raw = span / want, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

export interface SvgOptions {
  readonly width?: number;
  readonly height?: number;
  /** Colours: the graph, the other side of an equation, the region, axes and grid. */
  readonly color?: string;
  readonly color2?: string;
  readonly fill?: string;
  readonly axis?: string;
  readonly grid?: string;
  /** Names of the axes (default: the plot's variable and y). */
  readonly xName?: string;
  readonly yName?: string;
}

/**
 * The graph as a self-contained SVG drawing (a string): grid, axes with numbers, the region, the curves and the answers
 * of an equation. Colours are CSS values, `currentColor` by default.
 */
export function graphSvg(plot: Plot, values: Readonly<Record<string, number>>, view: View, opts: SvgOptions = {}): string {
  const W = opts.width ?? 400, H = opts.height ?? 300;
  const color = opts.color ?? "#1f6feb", color2 = opts.color2 ?? "#d1242f", fill = opts.fill ?? color;
  const axis = opts.axis ?? "currentColor", gridC = opts.grid ?? "currentColor";
  const v = view, sx = (x: number) => ((x - v.xmin) / (v.xmax - v.xmin)) * W, sy = (y: number) => H - ((y - v.ymin) / (v.ymax - v.ymin)) * H;
  const f = (n: number) => (Math.round(n * 10) / 10).toString();
  const g = graphOf(plot, values, view, W, H);
  const parts: string[] = [];
  // grid and numbers
  const stx = tickStep(v.xmax - v.xmin, W / 60), sty = tickStep(v.ymax - v.ymin, H / 45);
  const ax = Math.min(H - 4, Math.max(4, sy(0))), ay = Math.min(W - 4, Math.max(4, sx(0)));
  let lines = "", nums = "";
  for (let x = Math.ceil(v.xmin / stx) * stx; x <= v.xmax; x += stx) {
    if (Math.abs(x) < stx / 2) continue;
    lines += `M${f(sx(x))} 0V${H}`;
    if (sx(x) < 12 || sx(x) > W - 12) continue; // no number cut in half at the edge
    nums += `<text x="${f(sx(x))}" y="${f(Math.min(H - 3, ax + 13))}" text-anchor="middle">${numberNl(x)}</text>`;
  }
  for (let y = Math.ceil(v.ymin / sty) * sty; y <= v.ymax; y += sty) {
    if (Math.abs(y) < sty / 2) continue;
    lines += `M0 ${f(sy(y))}H${W}`;
    if (sy(y) < 16 || sy(y) > H - 6) continue;
    const right = ay < 30;
    nums += `<text x="${f(right ? ay + 4 : ay - 4)}" y="${f(sy(y) + 4)}" text-anchor="${right ? "start" : "end"}">${numberNl(y)}</text>`;
  }
  parts.push(`<path d="${lines}" stroke="${gridC}" stroke-opacity=".12" stroke-width="1" fill="none"/>`);
  if (g.region && g.region.length) {
    const d = g.region.map((r) => `M${f(sx(r.x0))} ${f(sy(r.y1))}H${f(sx(r.x1))}V${f(sy(r.y0))}H${f(sx(r.x0))}Z`).join("");
    parts.push(`<path d="${d}" fill="${fill}" fill-opacity=".18" stroke="none" shape-rendering="crispEdges"/>`);
  }
  // axes with arrows and names
  const xName = opts.xName ?? (plot.kind === "function" || plot.kind === "equation" ? plot.variable : "x"), yName = opts.yName ?? "y";
  parts.push(`<g stroke="${axis}" stroke-width="1.2" fill="none"><path d="M0 ${f(ax)}H${W}M${f(ay)} ${H}V0"/>` +
    `<path d="M${W - 7} ${f(ax - 4)}L${W} ${f(ax)}L${W - 7} ${f(ax + 4)}M${f(ay - 4)} 7L${f(ay)} 0L${f(ay + 4)} 7"/></g>`);
  parts.push(`<g fill="${axis}" font-size="11" font-family="system-ui, sans-serif" fill-opacity=".75">${nums}` +
    `<text x="${W - 4}" y="${f(ax - 7)}" text-anchor="end" font-style="italic" font-size="13" fill-opacity="1">${xName}</text>` +
    `<text x="${f(ay + 7)}" y="12" font-style="italic" font-size="13" fill-opacity="1">${yName}</text></g>`);
  // curves
  const path = (c: readonly Pt[]) => c.map((p, i) => `${i ? "L" : "M"}${f(sx(p.x))} ${f(sy(p.y))}`).join("");
  g.curves.forEach((c, k) => {
    const col = g.sides && g.sides[k] === 1 ? color2 : color;
    parts.push(`<path d="${path(c)}" stroke="${col}" stroke-width="2.2" fill="none" stroke-linejoin="round" stroke-linecap="round"${g.dashed ? ' stroke-dasharray="7 5"' : ""}/>`);
  });
  for (const p of g.solutions || []) {
    if (p.x < v.xmin || p.x > v.xmax || p.y < v.ymin || p.y > v.ymax) continue;
    parts.push(`<circle cx="${f(sx(p.x))}" cy="${f(sy(p.y))}" r="4.5" fill="${axis}"/>` +
      `<path d="M${f(sx(p.x))} ${f(sy(p.y))}V${f(ax)}" stroke="${axis}" stroke-dasharray="3 3" stroke-opacity=".6"/>`);
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" overflow="hidden">${parts.join("")}</svg>`;
}
