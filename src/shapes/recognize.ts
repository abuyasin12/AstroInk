import type { Stroke } from "../contract/ink.ts";
import { shapeInfo, type Shape2D, type ShapeKind } from "./catalog.ts";
import { solidHyps, type SolidGeometry } from "./solids.ts";
import {
  add, bbox, boxDiag, segDist, circularMean, cross, deg, dist, dot, ellipseFit, intersect, lineFit, mean, mul, norm, pathLength,
  pca, peaks, polygonArea, polygonErr, r2, rad, resample, rotate, rp, simplify, sub, thin, turn, turning, unit,
  type Ellipse, type Pt,
} from "./geometry.ts";

/**
 * Recognition of drawn 2D shapes, lines and arrows from ink, by geometry (no trained model):
 * every hypothesis is fitted to the ink, and its cost says how far the ink is from the clean
 * shape. The costs become percentages by a softmax; they are NOT calibrated probabilities
 * (scoreKind "geometric_fit"). Each candidate carries the clean shape ("geometry" and an SVG
 * path in the input's coordinates), so a whiteboard can replace the sketch by it.
 *
 * Steps: a dot (tiny or filled in) -> dashed line / dashed arrow (several short straight
 * strokes in a chain) -> arrow (a long shaft with wings at an end) -> straight line -> closed
 * shapes. Closed shapes are analysed on one loop through all strokes: sharp convex and concave
 * corners (turning angle at two scales) decide between star, cloud, heart, speech bubble and
 * polygon; an ellipse fit and a polygon fit (lines through the sides) compete on their error.
 */

export type Geometry =
  | { readonly type: "polyline"; readonly points: readonly Pt[]; readonly dashed: boolean }
  | { readonly type: "arrow"; readonly points: readonly Pt[]; readonly heads: "end" | "both"; readonly headLength: number; readonly dashed: boolean }
  | { readonly type: "ellipse"; readonly cx: number; readonly cy: number; readonly rx: number; readonly ry: number; readonly rotation: number; readonly filled: boolean }
  | { readonly type: "polygon"; readonly points: readonly Pt[]; readonly regular: boolean; readonly properties: readonly string[] }
  | { readonly type: "star"; readonly cx: number; readonly cy: number; readonly outer: number; readonly inner: number; readonly rotation: number; readonly points: readonly Pt[] }
  | { readonly type: "heart"; readonly cx: number; readonly cy: number; readonly width: number; readonly height: number; readonly rotation: number; readonly points: readonly Pt[] }
  | { readonly type: "cloud"; readonly cx: number; readonly cy: number; readonly rx: number; readonly ry: number; readonly rotation: number; readonly bumps: number; readonly points: readonly Pt[] }
  | { readonly type: "speech_bubble"; readonly cx: number; readonly cy: number; readonly rx: number; readonly ry: number; readonly rotation: number; readonly tail: Pt; readonly points: readonly Pt[] }
  | SolidGeometry;

export interface ShapeCandidate {
  readonly shape: ShapeKind;
  readonly nl: string;
  readonly en: string;
  /** Share among the candidates (softmax of the fit costs); not calibrated. */
  readonly p: number;
  /** How far the ink is from the clean shape (0 = perfect; above ~3 = not this shape). */
  readonly cost: number;
  readonly geometry: Geometry;
  /** SVG path data of the clean shape in the input's coordinates (rotation: degrees, clockwise on screen). */
  readonly svg: string;
  /** Solids only: SVG path data of the hidden lines, to be drawn dashed. */
  readonly svgHidden?: string;
}

export interface ShapeResult {
  /** proposal: a shape was found; none: nothing fits well (candidates may still be given); empty: no ink. */
  readonly status: "proposal" | "none" | "empty";
  readonly candidates: readonly ShapeCandidate[];
  readonly strokeIds: readonly string[];
  readonly scoreKind: "geometric_fit";
  readonly calibrated: false;
}

export interface ShapeOptions {
  /** Ink no larger than this (bounding-box diagonal, input units) is a dot. Default 14. */
  readonly dotSize?: number;
  /** Straighten lines and edges that are within this many degrees of horizontal / vertical. Default 6. */
  readonly snapDegrees?: number;
  /** Most candidates returned. Default 5. */
  readonly topK?: number;
}

/** `match`: the closed path the ink is compared with, when that is not the geometry's outline (a pentagram). */
interface Hyp { shape: ShapeKind; cost: number; geometry: Geometry; match?: Pt[] }
interface Piece { pts: Pt[]; len: number; stroke: number; straight: boolean }

const MAX_COST = 3;
const MAX_COST_CLEAR = 5;
const CIRCLE_Q = 0.74;
const CLEAR_MARGIN = 3;
const OPEN = new Set<ShapeKind>(["line", "dashed_line", "arrow", "dashed_arrow", "dot"]);

export function recognizeShapes(strokes: readonly Stroke[], o: ShapeOptions = {}): ShapeResult {
  const dotSize = o.dotSize ?? 14, snap = rad(o.snapDegrees ?? 6), topK = o.topK ?? 5;
  const ids = strokes.filter((s) => s.points.length > 0).map((s) => s.id);
  const raw = strokes.filter((s) => s.points.length > 0).map((s) => s.points.map((p) => ({ x: p.x, y: p.y })));
  if (!raw.length) return { status: "empty", candidates: [], strokeIds: [], scoreKind: "geometric_fit", calibrated: false };
  const hyps = hypotheses(raw, dotSize, snap);
  if (raw.length >= 2) unexplained(hyps, raw);
  // solids: drawn in more than one stroke and nothing flat fits very well, or nothing flat fits well
  // (the fit takes some 100 ms; a solid never costs much below 1)
  const flat = Math.min(...hyps.map((h) => h.cost));
  if ((raw.length >= 2 && flat > 0.7) || flat > 1.2) hyps.push(...solidHyps(raw, snap));
  return finish(hyps, ids, topK);
}

/** A closed flat shape must explain all the ink: ink far from its outline (a line inside a circle,
 *  the base of a cone under a triangle) costs. */
function unexplained(hyps: Hyp[], raw: Pt[][]): void {
  const all = raw.flat(), D = boxDiag(bbox(all));
  const total = raw.reduce((s, x) => s + pathLength(x), 0) || 1;
  const ink = raw.flatMap((s) => (s.length < 2 ? s : resample(s, Math.max(2, Math.round((60 * pathLength(s)) / total)))));
  for (const h of hyps) {
    const g = h.geometry;
    let outline: readonly Pt[] | null = null;
    // (not a star: drawn as a pentagram its lines cross the middle; it is compared with its clean star already)
    if (g.type === "polygon" || g.type === "heart" || g.type === "cloud" || g.type === "speech_bubble") outline = g.points;
    else if (g.type === "ellipse" && !g.filled) {
      const r = rad(g.rotation);
      outline = Array.from({ length: 32 }, (_, i) => {
        const t = (2 * Math.PI * i) / 32, x = g.rx * Math.cos(t), y = g.ry * Math.sin(t);
        return { x: g.cx + x * Math.cos(r) - y * Math.sin(r), y: g.cy + x * Math.sin(r) + y * Math.cos(r) };
      });
    }
    if (!outline) continue;
    const far = ink.filter((p) => {
      for (let i = 0; i < outline!.length; i++) if (segDist(p, outline![i]!, outline![(i + 1) % outline!.length]!) < 0.06 * D) return false;
      return true;
    }).length / Math.max(ink.length, 1);
    h.cost += Math.max(0, far - 0.04) / 0.04;
  }
}

function finish(hyps: Hyp[], ids: string[], topK: number): ShapeResult {
  const best = new Map<ShapeKind, Hyp>();
  for (const h of hyps) if (!best.has(h.shape) || best.get(h.shape)!.cost > h.cost) best.set(h.shape, h);
  const list = [...best.values()].sort((a, b) => a.cost - b.cost).slice(0, topK);
  const z = list.reduce((s, h) => s + Math.exp(-h.cost), 0);
  const candidates = list.map((h) => {
    const info = shapeInfo(h.shape);
    const hidden = h.geometry.type === "solid" ? { svgHidden: h.geometry.hidden.map((l) => poly(l, false)).join(" ") } : {};
    return { shape: h.shape, nl: info.nl, en: info.en, p: Math.round((Math.exp(-h.cost) / z) * 1000) / 1000, cost: r2(h.cost), geometry: h.geometry, svg: svgOf(h.geometry), ...hidden };
  });
  // a good fit, or a rougher closed shape that nothing else comes near (not for lines: a squiggle has only that one)
  // (a flat shape's rivals here are flat shapes: a solid that fits roughly does not block it)
  const flat0 = candidates[0]?.geometry.type !== "solid";
  const c0 = candidates[0]?.cost ?? Infinity, c1 = candidates.slice(1).find((c) => !flat0 || c.geometry.type !== "solid")?.cost ?? Infinity;
  const closed = !!candidates[0] && !OPEN.has(candidates[0].shape);
  const status = c0 <= MAX_COST || (closed && c0 <= MAX_COST_CLEAR && c1 - c0 >= CLEAR_MARGIN) ? "proposal" : "none";
  return { status, candidates, strokeIds: ids, scoreKind: "geometric_fit", calibrated: false };
}

function hypotheses(raw: Pt[][], dotSize: number, snap: number): Hyp[] {
  const all = raw.flat();
  const bb = bbox(all);
  const D = Math.max(boxDiag(bb), 1e-9);
  const w = bb.x1 - bb.x0, h = bb.y1 - bb.y0;
  const strokes = raw.map((s) => thin(s, D / 400));
  const total = strokes.reduce((s, p) => s + pathLength(p), 0);
  const hyps: Hyp[] = [];

  // --- dot: tiny, or filled in (far more ink than the outline of its box)
  const filled = total > 3.2 * Math.PI * (w + h) / 2 && Math.min(w, h) > 0.45 * Math.max(w, h);
  if (D <= dotSize || filled) {
    const r = Math.max(w, h, 2) / 2;
    hyps.push({ shape: "dot", cost: 0.2, geometry: ell({ cx: (bb.x0 + bb.x1) / 2, cy: (bb.y0 + bb.y1) / 2, rx: r, ry: r, rotation: 0 }, true) });
    if (D <= dotSize) return hyps;
  }

  const pieces = strokes.flatMap((s, i) => splitPieces(s, D, i));

  // --- dashed line or dashed arrow
  const dashed = dashedHyps(strokes, pieces, D, snap);
  hyps.push(...dashed);
  if (dashed.some((x) => x.cost < 1.5)) return hyps;

  // --- arrow
  hyps.push(...arrowHyps(pieces, D, snap));

  // --- straight line
  const lf = lineFit(all);
  const lineCost = (lf.maxOff / Math.max(lf.length, 1e-9)) / 0.03 + (strokes.length > 3 ? 0.5 : 0);
  hyps.push({ shape: "line", cost: lineCost, geometry: { type: "polyline", points: snapLine(lf.a, lf.b, snap), dashed: false } });

  // --- closed shapes
  const loop = closeLoop(strokes, D);
  if (loop) hyps.push(...closedHyps(loop, snap, filled));
  return hyps;
}

/* ------------------------------------------------------------------ pieces */

function splitPieces(pts: Pt[], D: number, stroke: number): Piece[] {
  const len = pathLength(pts);
  if (pts.length < 2 || len < D * 0.03) return [{ pts: [pts[0]!, pts[pts.length - 1]!], len, stroke, straight: true }];
  const n = Math.max(8, Math.min(200, Math.round(len / (D / 60))));
  const rs = resample(pts, n);
  const t = turning(rs, 2, false);
  const cuts = peaks(t, rad(55), 3, false).filter((i) => i >= 2 && i <= n - 3);
  const out: Piece[] = [];
  let a = 0;
  for (const c of [...cuts, n - 1]) {
    const p = rs.slice(a, c + 1);
    const l = pathLength(p);
    const f = lineFit(p);
    out.push({ pts: p, len: l, stroke, straight: f.maxOff <= Math.max(0.08 * l, D * 0.01) });
    a = c;
  }
  return out;
}

const first = (p: Piece) => p.pts[0]!;
const last = (p: Piece) => p.pts[p.pts.length - 1]!;

/** Point at arc length `d` from the start of a polyline. */
function along(ps: readonly Pt[], d: number): Pt {
  let acc = 0;
  for (let i = 1; i < ps.length; i++) {
    const s = dist(ps[i - 1]!, ps[i]!);
    if (acc + s >= d && s > 0) return add(ps[i - 1]!, mul(sub(ps[i]!, ps[i - 1]!), (d - acc) / s));
    acc += s;
  }
  return ps[ps.length - 1]!;
}

interface Head { wings: Piece[]; sides: Set<number>; apex: Pt }

/** Wings at each end of a shaft: pieces starting near the end, going back at 12-80 degrees. */
function findHeads(shaft: readonly Pt[], others: readonly Piece[], D: number, slack = 0): { start: Head | null; end: Head | null; used: Set<Piece> } {
  const len = pathLength(shaft);
  const used = new Set<Piece>();
  const at = (tip: Pt, inward: Pt): Head | null => {
    const back = unit(sub(inward, tip));
    const tol = Math.max(0.14 * len, 0.03 * D) + slack;
    const head: Head = { wings: [], sides: new Set(), apex: tip };
    const apex: Pt[] = [];
    for (const q of others) {
      if (used.has(q)) continue;
      const d0 = dist(first(q), tip), d1 = dist(last(q), tip);
      if (Math.min(d0, d1) > tol) continue;
      // the apex is the end further out along the shaft (behind a dashed shaft's tip, the wing's far end can be nearer)
      const out0 = dot(sub(first(q), tip), back) <= dot(sub(last(q), tip), back);
      const near = out0 ? first(q) : last(q), far = out0 ? last(q) : first(q);
      if (dist(near, tip) > tol) continue;
      const v = sub(far, near), wl = norm(v);
      if (wl < 0.05 * len || wl > 0.6 * len || lineFit(q.pts).maxOff > 0.15 * q.len + 0.01 * D) continue;
      const a = Math.abs(deg(turn(back, v)));
      if (a < 12 || a > 80) continue;
      used.add(q);
      apex.push(near);
      head.wings.push(q);
      head.sides.add(Math.sign(cross(back, v)));
    }
    return head.wings.length ? { ...head, apex: mean(apex) } : null;
  };
  const rev = [...shaft].reverse();
  const end = at(shaft[shaft.length - 1]!, along(rev, Math.min(0.2 * len, 0.1 * D + 1e-9)));
  const start = at(shaft[0]!, along(shaft, Math.min(0.2 * len, 0.1 * D + 1e-9)));
  return { start, end, used };
}

function arrowFrom(shaftIn: readonly Pt[], heads: { start: Head | null; end: Head | null }, dashed: boolean, D: number, snap: number): Hyp | null {
  if (!heads.start && !heads.end) return null;
  let shaft = [...shaftIn];
  // a dashed shaft stops a gap before the head: run it to the head's apex
  if (heads.end && dist(heads.end.apex, shaft[shaft.length - 1]!) > 0.01 * D) shaft.push(heads.end.apex);
  if (heads.start && dist(heads.start.apex, shaft[0]!) > 0.01 * D) shaft.unshift(heads.start.apex);
  if (heads.start && !heads.end) shaft = shaft.reverse();
  const hs = [heads.start, heads.end].filter((x): x is Head => !!x);
  const wingLen = mean(hs.flatMap((x) => x.wings.map((q) => ({ x: dist(first(q), last(q)), y: 0 })))).x;
  const lf = lineFit(shaft);
  const straight = lf.maxOff <= 0.06 * lf.length;
  let points: Pt[];
  if (straight) {
    const [a, b] = snapLine(lf.a, lf.b, snap);
    points = dist(a!, shaft[0]!) <= dist(b!, shaft[0]!) ? [a!, b!] : [b!, a!];
  } else points = simplify(shaft, D * 0.012).map(rp);
  let cost = 0.3;
  for (const x of hs) cost += x.sides.size < 2 ? 0.7 : 0;
  return { shape: dashed ? "dashed_arrow" : "arrow", cost, geometry: { type: "arrow", points, heads: hs.length === 2 ? "both" : "end", headLength: r2(wingLen), dashed } };
}

function arrowHyps(pieces: Piece[], D: number, snap: number): Hyp[] {
  const real = pieces.filter((p) => p.len >= 0.02 * D);
  if (real.length < 2) return [];
  const sum = real.reduce((s, p) => s + p.len, 0);
  const shaft = real.reduce((a, b) => (b.len > a.len ? b : a));
  if (shaft.len < 0.4 * sum) return [];
  if (dist(first(shaft), last(shaft)) < 0.5 * shaft.len) return []; // a loop, not a shaft
  const others = real.filter((p) => p !== shaft);
  const heads = findHeads(shaft.pts, others, D);
  const rest = others.filter((p) => !heads.used.has(p)).reduce((s, p) => s + p.len, 0);
  const hyp = arrowFrom(shaft.pts, heads, false, D, snap);
  if (!hyp) return [];
  hyp.cost += (rest / shaft.len) / 0.05;
  return [hyp];
}

/* ------------------------------------------------------------------ dashed */

function dashedHyps(strokes: Pt[][], pieces: Piece[], D: number, snap: number): Hyp[] {
  const byStroke = strokes.map((_, i) => pieces.filter((p) => p.stroke === i));
  const dashLike = (q: Piece) => q.len <= 0.4 * D && lineFit(q.pts).maxOff <= Math.max(0.2 * q.len, 0.02 * D);
  let dashes = byStroke.filter((ps) => ps.length === 1 && dashLike(ps[0]!)).map((ps) => ps[0]!);
  if (dashes.length < 3 || dashes.length < 0.5 * strokes.length) return [];
  // two straight strokes meeting at an angle are an arrowhead, not dashes
  const touch = 0.035 * D;
  const head = new Set<Piece>();
  for (const a of dashes) for (const b of dashes) {
    if (a === b) continue;
    const ends = [[first(a), first(b)], [first(a), last(b)], [last(a), first(b)], [last(a), last(b)]] as const;
    if (!ends.some(([p, q]) => dist(p, q) < touch)) continue;
    const ang = Math.abs(deg(turn(sub(last(a), first(a)), sub(last(b), first(b)))));
    if (ang > 25 && ang < 155) { head.add(a); head.add(b); }
  }
  dashes = dashes.filter((d) => !head.has(d));
  if (dashes.length < 3) return [];
  // chain from the dash at one end of the principal axis, nearest end next
  const centres = dashes.map((d) => mean(d.pts));
  const ax = pca(centres);
  let cur = dashes.reduce((a, b, i) => (dot(sub(centres[i]!, ax.c), ax.dir) < dot(sub(mean(a.pts), ax.c), ax.dir) ? b : a));
  const left = new Set(dashes);
  left.delete(cur);
  const s0 = dot(sub(first(cur), ax.c), ax.dir) <= dot(sub(last(cur), ax.c), ax.dir);
  const chain: Pt[] = s0 ? [first(cur), last(cur)] : [last(cur), first(cur)];
  let maxGap = 0, dashLen = cur.len;
  while (left.size) {
    const end = chain[chain.length - 1]!;
    let best: Piece | null = null, bd = Infinity, flip = false;
    for (const q of left) {
      const a = dist(end, first(q)), b = dist(end, last(q));
      if (Math.min(a, b) < bd) { bd = Math.min(a, b); best = q; flip = b < a; }
    }
    left.delete(best!);
    maxGap = Math.max(maxGap, bd);
    dashLen += best!.len;
    chain.push(...(flip ? [last(best!), first(best!)] : [first(best!), last(best!)]));
    cur = best!;
  }
  const chainLen = pathLength(chain);
  const cover = dashLen / Math.max(chainLen, 1e-9);
  if (cover < 0.12 || cover > 0.93 || maxGap > 0.35 * D) return [];
  const others = pieces.filter((p) => !dashes.includes(p) && p.len >= 0.02 * D);
  const lf = lineFit(chain);
  const straight = lf.maxOff <= 0.06 * lf.length;
  const points = straight ? snapLine(lf.a, lf.b, snap) : simplify(chain, D * 0.02).map(rp);
  const base = (cover > 0.85 ? (cover - 0.85) / 0.03 : 0);
  if (!others.length) return [{ shape: "dashed_line", cost: 0.3 + base, geometry: { type: "polyline", points, dashed: true } }];
  const heads = findHeads(straight ? points : chain, others, D, maxGap);
  const rest = others.filter((p) => !heads.used.has(p)).reduce((s, p) => s + p.len, 0);
  const hyp = arrowFrom(straight ? points : chain, heads, true, D, snap);
  if (!hyp) return [];
  hyp.cost += base + (rest / chainLen) / 0.05;
  return [hyp];
}

/* ------------------------------------------------------------------ closing the loop */

/** One path through all strokes (nearest ends joined), closed when its ends meet or overlap; else null. */
function closeLoop(strokes: Pt[][], D: number): Pt[] | null {
  const rest = strokes.filter((s) => s.length).map((s) => [...s]).sort((a, b) => pathLength(b) - pathLength(a));
  let path = rest.shift()!;
  while (rest.length) {
    let bi = 0, bd = Infinity, mode = 0;
    rest.forEach((s, i) => {
      const e = path[path.length - 1]!, b = path[0]!;
      const opts = [dist(e, s[0]!), dist(e, s[s.length - 1]!), dist(b, s[s.length - 1]!), dist(b, s[0]!)];
      opts.forEach((d, m) => { if (d < bd) { bd = d; bi = i; mode = m; } });
    });
    const s = rest.splice(bi, 1)[0]!;
    if (mode === 0) path = [...path, ...s];
    else if (mode === 1) path = [...path, ...s.reverse()];
    else if (mode === 2) path = [...s, ...path];
    else path = [...s.reverse(), ...path];
  }
  const n = 256;
  const rs = resample(path, n);
  const gap = dist(rs[0]!, rs[n - 1]!);
  if (gap < 0.04 * D) return rs;
  // overshoot: the ends pass each other; cut where the end region comes closest to the start region
  let bi = 0, bj = n - 1, bd = Infinity;
  for (let i = 0; i < 52; i++) for (let j = n - 52; j < n; j++) {
    const d = dist(rs[i]!, rs[j]!);
    if (d < bd) { bd = d; bi = i; bj = j; }
  }
  // join the two ends at their midpoint, so the seam makes no spike
  if (bd < 0.06 * D) return [mean([rs[bi]!, rs[bj]!]), ...rs.slice(bi + 1, bj)];
  if (gap < Math.max(0.2 * D, 0.07 * pathLength(rs))) return rs;
  return null;
}

/** Whether the ink closes into one loop (for measuring: an unfinished outline is no fair test). */
export function inkCloses(strokes: readonly Stroke[]): boolean {
  const raw = strokes.map((s) => s.points.map((p) => ({ x: p.x, y: p.y }))).filter((s) => s.length);
  if (!raw.length) return false;
  const D = Math.max(boxDiag(bbox(raw.flat())), 1e-9);
  return closeLoop(raw.map((s) => thin(s, D / 400)), D) !== null;
}

/* ------------------------------------------------------------------ closed shapes */

interface Corner { i: number; a: number; sharp: boolean }

function closedHyps(loopIn: Pt[], snap: number, filled: boolean): Hyp[] {
  const N = 128;
  let L = resample(loopIn, N, true);
  if (polygonArea(L) < 0) L = L.reverse();
  const T1 = turning(L, 1, true), T2 = turning(L, 2, true), T4 = turning(L, 4, true);
  const winding = Math.round(T1.reduce((s, v) => s + v, 0) / (2 * Math.PI));
  const corners: Corner[] = peaks(T4, rad(30), 4, true).map((i) => ({ i, a: T4[i]!, sharp: Math.abs(T2[i]!) / Math.abs(T4[i]!) > 0.68 }));
  const convex = corners.filter((c) => c.a > 0), concave = corners.filter((c) => c.a < 0);
  const sharpConvex = convex.filter((c) => c.sharp && c.a > rad(45));
  const bb = bbox(L);
  const scale = Math.sqrt(Math.max((bb.x1 - bb.x0) * (bb.y1 - bb.y0), 1e-9));
  const cdist = (a: number, b: number) => Math.min(Math.abs(a - b), N - Math.abs(a - b));
  const hyps: Hyp[] = [];

  // ellipse family
  const ef = ellipseFit(L);
  const eCost = (ef.meanErr / scale) / 0.012 + 0.25 * sharpConvex.length + 0.12 * convex.filter((c) => c.sharp).length;
  const q = ef.e.ry / ef.e.rx;
  const circ = { ...ef.e, rx: (ef.e.rx + ef.e.ry) / 2, ry: (ef.e.rx + ef.e.ry) / 2, rotation: 0 };
  // hand-drawn circles have an axis ratio around 0.83 (one in ten below 0.7, Quick, Draw!)
  hyps.push({ shape: "circle", cost: eCost + Math.max(0, CIRCLE_Q - q) / 0.04, geometry: ell(circ, filled) });
  hyps.push({ shape: "ellipse", cost: eCost + 0.1 + Math.max(0, q - CIRCLE_Q) / 0.04, geometry: ell(snapEllipse(ef.e, snap), filled) });

  // star drawn as a pentagram (one loop, winding twice)
  const tips = convex.filter((c) => c.a > rad(95));
  if ((Math.abs(winding) === 2 || !concave.length) && tips.length >= 4 && tips.length <= 6) {
    const g = star(L, tips.map((c) => L[c.i]!), null, snap) as Extract<Geometry, { type: "star" }>;
    // drawn as five lines through the middle: compare with the pentagram, not with the outline
    const pentagram = [0, 4, 8, 2, 6].map((k) => g.points[k]!);
    hyps.push({ shape: "star", cost: 0.3 + Math.abs(tips.length - 5) * 0.8, geometry: g, match: Math.abs(winding) === 2 ? pentagram : undefined });
  }
  // star drawn as its outline: tips and notches alternate
  if (sharpConvex.length >= 4 && sharpConvex.length <= 6 && concave.length >= 4 && concave.length <= 6) {
    hyps.push({ shape: "star", cost: 0.4 + Math.abs(sharpConvex.length - 5) * 0.5 + Math.abs(concave.length - 5) * 0.5,
      geometry: star(L, sharpConvex.map((c) => L[c.i]!), concave.map((c) => L[c.i]!), snap) });
  }
  // cloud: bumps between three or more notches, no sharp tips
  // (quickly drawn bumps can be pointed: allow some, but no star tips)
  const pointed = sharpConvex.length;
  if (concave.length >= 3 && tips.length <= 2 && pointed <= concave.length) {
    hyps.push({ shape: "cloud", cost: 0.4 + (concave.length === 3 ? 0.4 : 0) + pointed * 0.35 + tips.length * 0.5, geometry: cloud(L, concave, snap) });
  }
  // heart: one deep notch (top) and a tip opposite it
  const deep = mergeClose(concave.filter((c) => c.a < -rad(60)), 8, N);
  if (deep.length === 1) {
    const top = deep[0]!;
    const opp = convex.filter((c) => c.a > rad(60) && cdist(c.i, top.i) >= N / 4);
    if (opp.length) {
      const tip = opp.reduce((a, b) => (b.a > a.a ? b : a));
      const extraTips = sharpConvex.filter((c) => c !== tip && c.a > rad(70)).length;
      const extraNotches = concave.filter((c) => c !== top && cdist(c.i, top.i) > 8).length;
      const sep = cdist(tip.i, top.i);
      hyps.push({ shape: "heart", cost: 0.3 + extraTips * 0.5 + extraNotches * 0.4 + (sep < N / 3 ? 0.8 : 0) + (tip.sharp ? 0 : 0.4),
        geometry: heart(L, L[top.i]!, L[tip.i]!, snap) });
    }
  }
  // speech bubble: a sharp tail between two notches close together
  if (concave.length >= 1 && concave.length <= 3 && sharpConvex.length >= 1) {
    for (const t of sharpConvex) {
      const near = concave.filter((c) => cdist(c.i, t.i) <= N / 6);
      if (!near.length) continue;
      const others = sharpConvex.length - 1;
      // a tail right at the seam is more often a hook from closing the loop
      const atSeam = Math.min(t.i, N - t.i) <= N / 20 ? 0.8 : 0;
      const cost = 0.4 + (near.length === 1 ? 0.6 : 0) + others * 0.6 + (concave.length - near.length) * 0.8 + atSeam;
      hyps.push({ shape: "speech_bubble", cost, geometry: bubble(L, t.i, near.map((c) => c.i), snap) });
    }
  }

  // polygons: convex corners only, or all corners for a concave polygon
  // (also with weaker corners, for flat corners such as an octagon's or an obtuse trapezium's)
  if (Math.abs(winding) < 2 && tips.length < 4) {
    const weak = peaks(T4, rad(17), 3, true).map((i) => ({ i, a: T4[i]!, sharp: true }));
    // with dents in the ink, also try the convex corners only: a hand-drawn hexagon often has a small dent
    const sets: [Corner[], number][] = [[convex, 22], [weak.filter((c) => c.a > 0), 14]];
    if (concave.length) sets.unshift([corners, 22]);
    for (const [set, merge] of sets) {
      const poly = fitPolygon(L, set.map((c) => c.i), scale, rad(merge));
      if (!poly) continue;
      const turns = poly.map((p, i) => turn(sub(p, poly[(i - 1 + poly.length) % poly.length]!), sub(poly[(i + 1) % poly.length]!, p)));
      const flat = turns.filter((t) => Math.abs(t) < rad(30)).length;
      const isHollow = turns.some((t) => t < -rad(10));
      const pCost = (polygonErr(L, poly) / scale) / 0.012 + 0.1 * poly.length + 0.6 * flat;
      // a hollow polygon with many corners is more often a wobbly cloud or star than meant as such
      const hollow = isHollow ? 0.6 + 0.25 * Math.max(0, poly.length - 6) : 0;
      hyps.push(...polygonHyps(poly, pCost + hollow, isHollow, snap));
    }
  }
  // the special shapes must also look like their clean outline
  for (const h of hyps) {
    const g = h.geometry;
    if (g.type === "star" || g.type === "heart" || g.type === "cloud" || g.type === "speech_bubble")
      h.cost += (polygonErr(L, h.match ?? g.points) / scale) / (g.type === "cloud" ? 0.035 : 0.025);
  }
  return hyps;
}

function mergeClose(cs: Corner[], gap: number, n: number): Corner[] {
  const out: Corner[] = [];
  for (const c of [...cs].sort((a, b) => a.i - b.i)) {
    const prev = out[out.length - 1];
    if (prev && Math.min(c.i - prev.i, n - (c.i - prev.i)) <= gap) continue;
    out.push(c);
  }
  if (out.length > 1 && Math.min(out[0]!.i + n - out[out.length - 1]!.i, out[out.length - 1]!.i - out[0]!.i) <= gap) out.pop();
  return out;
}

/** Lines through the points between consecutive corners; vertices where they meet. Nearly straight corners are dropped. */
function fitPolygon(L: Pt[], idx0: number[], scale: number, mergeBelow = rad(22)): Pt[] | null {
  let idx = [...idx0].sort((a, b) => a - b);
  const n = L.length;
  for (let iter = 0; iter < 20; iter++) {
    if (idx.length < 3) return null;
    const lines = idx.map((a, j) => {
      const b = idx[(j + 1) % idx.length]!;
      const span = (b - a + n) % n || n;
      const m = span > 6 ? 2 : 0;
      const pts: Pt[] = [];
      for (let k = m; k <= span - m; k++) pts.push(L[(a + k) % n]!);
      const f = pca(pts);
      const d = dot(f.dir, sub(L[b]!, L[a]!)) < 0 ? mul(f.dir, -1) : f.dir;
      return { c: f.c, d };
    });
    let weakest = -1, wa = mergeBelow;
    lines.forEach((l, j) => {
      const prev = lines[(j - 1 + lines.length) % lines.length]!;
      const a = Math.abs(turn(prev.d, l.d));
      if (a < wa) { wa = a; weakest = j; }
    });
    if (weakest >= 0) { idx = idx.filter((_, j) => j !== weakest); continue; }
    const verts = idx.map((ci, j) => {
      const prev = lines[(j - 1 + lines.length) % lines.length]!, l = lines[j]!;
      const v = intersect(prev.c, prev.d, l.c, l.d);
      return v && dist(v, L[ci]!) < 0.3 * scale ? v : L[ci]!;
    });
    // a very short side is a rounded corner seen as two: keep one corner of it
    const sides = verts.map((v, j) => dist(v, verts[(j + 1) % verts.length]!));
    const ms = sides.reduce((a, b) => a + b, 0) / sides.length;
    const short = sides.reduce((b, v, j) => (v < 0.2 * ms && (b < 0 || v < sides[b]!) ? j : b), -1);
    if (short >= 0 && idx.length > 3) { idx = idx.filter((_, j) => j !== short); continue; }
    return verts;
  }
  return null;
}

/* ------------------------------------------------------------------ polygon kinds */

function polygonHyps(poly: Pt[], cost: number, concave: boolean, snap: number): Hyp[] {
  const n = poly.length;
  const sides = poly.map((p, i) => dist(p, poly[(i + 1) % n]!));
  const ms = sides.reduce((s, v) => s + v, 0) / n;
  const sideDev = (Math.max(...sides) - Math.min(...sides)) / ms;
  const angles = poly.map((p, i) => Math.PI - Math.abs(turn(sub(p, poly[(i - 1 + n) % n]!), sub(poly[(i + 1) % n]!, p))));
  const gon = (shape: Shape2D, c: number, pts: Pt[], regular: boolean, props: string[] = []): Hyp =>
    ({ shape, cost: c, geometry: { type: "polygon", points: snapPolygon(pts, snap).map(rp), regular, properties: props } });
  if (concave) return [gon("polygon", cost, poly, false)];
  if (n === 3) {
    const props: string[] = [];
    if (angles.some((a) => Math.abs(deg(a) - 90) < 8)) props.push("right");
    if (sideDev < 0.12) props.push("equilateral");
    else if (sides.some((s, i) => Math.abs(s - sides[(i + 1) % 3]!) / ms < 0.08)) props.push("isosceles");
    return [gon("triangle", cost, sideDev < 0.12 ? regularPolygon(poly) : poly, sideDev < 0.12, props)];
  }
  if (n === 4) return quadHyps(poly, sides, angles, cost, snap);
  // one much shorter side is mostly a rounded corner of a shape with one corner fewer
  cost += Math.max(0, 0.45 - Math.min(...sides) / ms) / 0.15;
  const angDev = Math.max(...angles.map((a) => Math.abs(a - Math.PI * (n - 2) / n)));
  const regular = sideDev < 0.35 && deg(angDev) < 20;
  const named: Record<number, Shape2D> = { 5: "pentagon", 6: "hexagon", 8: "octagon" };
  const kind = named[n];
  const pts = regular ? regularPolygon(poly) : poly;
  const out = [gon(kind ?? "polygon", cost + (kind ? 0 : 0.3), pts, regular)];
  if (kind) out.push(gon("polygon", cost + 0.8, pts, regular));
  return out;
}

function quadHyps(v: Pt[], sides: number[], angles: number[], cost: number, snap: number): Hyp[] {
  const ms = sides.reduce((s, x) => s + x, 0) / 4;
  const equal = (Math.max(...sides) - Math.min(...sides)) / ms;
  const right = Math.max(...angles.map((a) => Math.abs(deg(a) - 90)));
  const lineAng = (a: Pt, b: Pt, c: Pt, d: Pt) => {
    const x = Math.abs(deg(turn(sub(b, a), sub(c, d))));
    return Math.min(x, 180 - x);
  };
  const par02 = lineAng(v[0]!, v[1]!, v[2]!, v[3]!), par13 = lineAng(v[1]!, v[2]!, v[3]!, v[0]!);
  const pMax = Math.max(par02, par13), pMin = Math.min(par02, par13);
  const hyp = (shape: Shape2D, c: number, pts: Pt[]): Hyp =>
    ({ shape, cost: cost + c, geometry: { type: "polygon", points: snapPolygon(pts, snap).map(rp), regular: shape === "square", properties: [] } });
  const h = (...xs: number[]) => Math.hypot(...xs);
  const sa = (sides[0]! + sides[2]!) / 2, sb = (sides[1]! + sides[3]!) / 2;
  const aspect = Math.max(sa, sb) / Math.max(Math.min(sa, sb), 1e-9);
  return [
    // hand-drawn right angles are often 10-15 degrees off; a trapezium needs one pair clearly not parallel
    // square or rectangle by the ratio of the opposite-side means (hand-drawn squares: around 1.13, Quick, Draw!)
    hyp("square", h(right / 15, (aspect - 1) / 0.25), rectangle(v, true)),
    hyp("rectangle", h(right / 15, Math.max(0, 0.25 - (aspect - 1)) / 0.08), rectangle(v, false)),
    hyp("rhombus", h(equal / 0.25, pMax / 9, Math.max(0, 14 - right) / 6), rhombus(v)),
    hyp("parallelogram", h(pMax / 9, Math.max(0, 14 - right) / 6, Math.max(0, 0.3 - equal) / 0.08), parallelogram(v)),
    hyp("trapezium", h(pMin / 7, Math.max(0, 18 - pMax) / 4), trapezium(v, par02 <= par13)),
    hyp("quadrilateral", 1.6, v),
  ];
}

/* ------------------------------------------------------------------ clean shapes */

function rectangle(v: Pt[], square: boolean): Pt[] {
  const e = v.map((p, i) => sub(v[(i + 1) % 4]!, p));
  const ang = (p: Pt) => Math.atan2(p.y, p.x);
  // edge directions modulo 90 degrees, averaged on the 4x circle
  const th = circularMean(e.map((x) => 4 * ang(x))) / 4;
  const u = { x: Math.cos(th), y: Math.sin(th) }, w = { x: -u.y, y: u.x };
  const c = mean(v);
  let a = 0, b = 0;
  for (const x of e) { a += Math.abs(dot(x, u)); b += Math.abs(dot(x, w)); }
  a /= 2; b /= 2;
  if (square) a = b = (a + b) / 2;
  // keep each vertex in its own quadrant
  return v.map((p) => {
    const d = sub(p, c);
    return add(c, add(mul(u, Math.sign(dot(d, u)) * a / 2), mul(w, Math.sign(dot(d, w)) * b / 2)));
  });
}

function rhombus(v: Pt[]): Pt[] {
  const c = mean(v);
  const d1 = sub(v[2]!, v[0]!), d2 = sub(v[3]!, v[1]!);
  const th = circularMean([2 * Math.atan2(d1.y, d1.x), 2 * (Math.atan2(d2.y, d2.x) - Math.PI / 2)]) / 2;
  const u = { x: Math.cos(th), y: Math.sin(th) }, w = { x: -u.y, y: u.x };
  const l1 = norm(d1) / 2, l2 = norm(d2) / 2;
  return [
    add(c, mul(u, Math.sign(dot(sub(v[0]!, c), u)) * l1)),
    add(c, mul(w, Math.sign(dot(sub(v[1]!, c), w)) * l2)),
    add(c, mul(u, Math.sign(dot(sub(v[2]!, c), u)) * l1)),
    add(c, mul(w, Math.sign(dot(sub(v[3]!, c), w)) * l2)),
  ];
}

function parallelogram(v: Pt[]): Pt[] {
  const c = mean(v);
  const a = mul(add(sub(v[1]!, v[0]!), sub(v[2]!, v[3]!)), 0.5);
  const b = mul(add(sub(v[3]!, v[0]!), sub(v[2]!, v[1]!)), 0.5);
  const h = (s: number, t: number) => add(c, add(mul(a, s / 2), mul(b, t / 2)));
  return [h(-1, -1), h(1, -1), h(1, 1), h(-1, 1)];
}

/** Make the parallel pair (0-1 and 2-3, or 1-2 and 3-0) exactly parallel, turning each about its midpoint. */
function trapezium(v0: Pt[], pair02: boolean): Pt[] {
  const v = pair02 ? v0 : [v0[1]!, v0[2]!, v0[3]!, v0[0]!];
  const s1 = sub(v[1]!, v[0]!), s2 = sub(v[2]!, v[3]!);
  const u = unit(add(unit(s1), unit(s2)));
  const m1 = mean([v[0]!, v[1]!]), m2 = mean([v[2]!, v[3]!]);
  const l1 = norm(s1) / 2, l2 = norm(s2) / 2;
  const out = [sub(m1, mul(u, l1)), add(m1, mul(u, l1)), add(m2, mul(u, l2)), sub(m2, mul(u, l2))];
  return pair02 ? out : [out[3]!, out[0]!, out[1]!, out[2]!];
}

function regularPolygon(v: Pt[]): Pt[] {
  const n = v.length, c = mean(v);
  const R = v.reduce((s, p) => s + dist(p, c), 0) / n;
  const sgn = polygonArea(v) >= 0 ? 1 : -1;
  const phi = circularMean(v.map((p, i) => Math.atan2(p.y - c.y, p.x - c.x) - sgn * 2 * Math.PI * i / n));
  return v.map((_, i) => ({ x: c.x + R * Math.cos(phi + sgn * 2 * Math.PI * i / n), y: c.y + R * Math.sin(phi + sgn * 2 * Math.PI * i / n) }));
}

function star(L: Pt[], tips: Pt[], notches: Pt[] | null, snap: number): Geometry {
  const c = mean(L);
  const R = tips.reduce((s, p) => s + dist(p, c), 0) / tips.length;
  let ratio = 0.382;
  if (notches?.length) ratio = Math.min(0.65, Math.max(0.3, notches.reduce((s, p) => s + dist(p, c), 0) / notches.length / R));
  let phi = circularMean(tips.map((p) => 5 * Math.atan2(p.y - c.y, p.x - c.x))) / 5;
  // a tip straight up (screen: -90 degrees) when close
  const up = -Math.PI / 2;
  const off = Math.atan2(Math.sin(5 * (phi - up)), Math.cos(5 * (phi - up))) / 5;
  if (Math.abs(off) < snap) phi = up;
  const points: Pt[] = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 ? R * ratio : R, a = phi + (i * Math.PI) / 5;
    points.push(rp({ x: c.x + r * Math.cos(a), y: c.y + r * Math.sin(a) }));
  }
  return { type: "star", cx: r2(c.x), cy: r2(c.y), outer: r2(R), inner: r2(R * ratio), rotation: r2(deg(phi - up)), points };
}

function heart(L: Pt[], top: Pt, tip: Pt, snap: number): Geometry {
  let u = unit(sub(tip, top));
  let rot = Math.atan2(u.y, u.x) - Math.PI / 2;
  if (Math.abs(rot) < snap * 2) { rot = 0; u = { x: 0, y: 1 }; }
  const v = { x: u.y, y: -u.x };
  let t0 = Infinity, t1 = -Infinity, s0 = Infinity, s1 = -Infinity;
  for (const p of L) {
    const t = dot(p, u), s = dot(p, v);
    t0 = Math.min(t0, t); t1 = Math.max(t1, t); s0 = Math.min(s0, s); s1 = Math.max(s1, s);
  }
  const H = t1 - t0, W = s1 - s0;
  const c = add(mul(u, (t0 + t1) / 2), mul(v, (s0 + s1) / 2));
  const points: Pt[] = [];
  for (let k = 0; k < 48; k++) {
    const t = (2 * Math.PI * k) / 48;
    const x = 16 * Math.sin(t) ** 3;
    const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)); // down; -12 .. 17
    const lx = (x / 32) * W, ly = ((y - 2.5) / 29) * H;
    points.push(rp(add(c, add(mul(u, ly), mul(v, lx)))));
  }
  return { type: "heart", cx: r2(c.x), cy: r2(c.y), width: r2(W), height: r2(H), rotation: r2(deg(rot)), points };
}

/** A cloud: one round bump between each pair of neighbouring notches, as high as the ink's bump. */
function cloud(L: Pt[], notches: Corner[], snap: number): Geometry {
  const e = snapEllipse(ellipseFit(L).e, snap);
  const ns = [...notches].sort((x, y) => x.i - y.i);
  const ctr = { x: e.cx, y: e.cy }, n = L.length;
  const points: Pt[] = [];
  ns.forEach((c, k) => {
    const j = ns[(k + 1) % ns.length]!.i;
    const A = L[c.i]!, B = L[j]!;
    const m = mean([A, B]), ch = Math.max(dist(A, B), 1e-9), a = unit(sub(B, A));
    let out = { x: -a.y, y: a.x };
    if (dot(out, sub(m, ctr)) < 0) out = mul(out, -1);
    let h = 0;
    for (let t = c.i; t !== j; t = (t + 1) % n) h = Math.max(h, dot(sub(L[t]!, m), out));
    for (let q = 0; q < 10; q++) {
      const s = q / 10;
      points.push(rp(add(m, add(mul(a, -(ch / 2) * Math.cos(Math.PI * s)), mul(out, h * Math.sin(Math.PI * s))))));
    }
  });
  return { type: "cloud", cx: r2(e.cx), cy: r2(e.cy), rx: r2(e.rx), ry: r2(e.ry), rotation: e.rotation, bumps: ns.length, points };
}

function bubble(L: Pt[], tip: number, notches: number[], snap: number): Geometry {
  const n = L.length;
  // the tail: from the notch before the tip to the notch after it (or symmetric when one notch)
  const off = (i: number) => ((i - tip + n + n / 2) % n) - n / 2; // signed index distance from the tip
  const ds = notches.map(off);
  const back = Math.min(...ds.filter((d) => d < 0), 0), fwd = Math.max(...ds.filter((d) => d > 0), 0);
  const reach = Math.max(-back, fwd, 6);
  const lo = back < 0 ? back : -reach, hi = fwd > 0 ? fwd : reach;
  const body = L.filter((_, i) => { const d = off(i); return d < lo - 1 || d > hi + 1; });
  const e = snapEllipse(ellipseFit(body.length >= 8 ? body : L).e, snap);
  const t = L[tip]!, ctr = { x: e.cx, y: e.cy }, rot = rad(e.rotation);
  const param = (p: Pt) => {
    const d = rotate(sub(p, ctr), { x: 0, y: 0 }, -rot);
    return Math.atan2(d.y / e.ry, d.x / e.rx);
  };
  const onE = (a: number) => add(ctr, rotate({ x: e.rx * Math.cos(a), y: e.ry * Math.sin(a) }, { x: 0, y: 0 }, rot));
  const at = param(t), half = 0.22;
  const points: Pt[] = [rp(t)];
  for (let k = 0; k <= 40; k++) points.push(rp(onE(at + half + ((2 * Math.PI - 2 * half) * k) / 40)));
  return { type: "speech_bubble", cx: r2(e.cx), cy: r2(e.cy), rx: r2(e.rx), ry: r2(e.ry), rotation: e.rotation, tail: rp(t), points };
}

/* ------------------------------------------------------------------ snapping and output */

function snapLine(a: Pt, b: Pt, snap: number): Pt[] {
  const d = sub(b, a);
  const ang = Math.atan2(d.y, d.x);
  const k = Math.round(ang / (Math.PI / 2)) * (Math.PI / 2);
  if (Math.abs(ang - k) < snap) {
    const c = mean([a, b]);
    return [rotate(a, c, k - ang), rotate(b, c, k - ang)].map(rp);
  }
  return [rp(a), rp(b)];
}

/** Turn the polygon about its centre when its edge closest to horizontal/vertical is within `snap` of it. */
function snapPolygon(v: Pt[], snap: number): Pt[] {
  let best = Infinity;
  for (let i = 0; i < v.length; i++) {
    const d = sub(v[(i + 1) % v.length]!, v[i]!);
    const a = Math.atan2(d.y, d.x);
    const off = a - Math.round(a / (Math.PI / 2)) * (Math.PI / 2);
    if (Math.abs(off) < Math.abs(best)) best = off;
  }
  if (Math.abs(best) >= snap) return v;
  const c = mean(v);
  return v.map((p) => rotate(p, c, -best));
}

function snapEllipse(e: Ellipse, snap: number): Ellipse & { rotation: number } {
  let r = e.rotation;
  const k = Math.round(r / (Math.PI / 2)) * (Math.PI / 2);
  if (Math.abs(r - k) < snap * 1.5) r = k;
  // rotation in degrees, in (-90, 90]
  let d = deg(r);
  while (d > 90) d -= 180;
  while (d <= -90) d += 180;
  return { ...e, rotation: r2(d) };
}

/** `e.rotation` in degrees. */
function ell(e: Ellipse, filled: boolean): Geometry {
  return { type: "ellipse", cx: r2(e.cx), cy: r2(e.cy), rx: r2(e.rx), ry: r2(e.ry), rotation: r2(e.rotation), filled };
}

const f = (v: number) => String(r2(v));
const poly = (ps: readonly Pt[], close: boolean) => ps.map((p, i) => `${i ? "L" : "M"}${f(p.x)} ${f(p.y)}`).join(" ") + (close ? " Z" : "");

function svgOf(g: Geometry): string {
  switch (g.type) {
    case "polyline": return poly(g.points, false);
    case "polygon": case "star": case "heart": case "cloud": case "speech_bubble": return poly(g.points, true);
    case "solid": return g.visible.map((l) => poly(l, false)).join(" ");
    case "ellipse": {
      const r = rad(g.rotation), dx = g.rx * Math.cos(r), dy = g.rx * Math.sin(r);
      return `M${f(g.cx - dx)} ${f(g.cy - dy)} A${f(g.rx)} ${f(g.ry)} ${f(g.rotation)} 1 1 ${f(g.cx + dx)} ${f(g.cy + dy)} A${f(g.rx)} ${f(g.ry)} ${f(g.rotation)} 1 1 ${f(g.cx - dx)} ${f(g.cy - dy)} Z`;
    }
    case "arrow": {
      const ps = g.points;
      const head = (tip: Pt, from: Pt) => {
        const b = unit(sub(from, tip));
        const w1 = add(tip, mul(rotate(b, { x: 0, y: 0 }, rad(28)), g.headLength));
        const w2 = add(tip, mul(rotate(b, { x: 0, y: 0 }, -rad(28)), g.headLength));
        return ` M${f(w1.x)} ${f(w1.y)} L${f(tip.x)} ${f(tip.y)} L${f(w2.x)} ${f(w2.y)}`;
      };
      let s = poly(ps, false) + head(ps[ps.length - 1]!, ps[ps.length - 2]!);
      if (g.heads === "both") s += head(ps[0]!, ps[1]!);
      return s;
    }
  }
}
