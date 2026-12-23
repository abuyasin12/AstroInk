import type { Shape3D } from "./catalog.ts";
import { bbox, boxDiag, dist, pathLength, r2, resample, rp, type Box, type Pt } from "./geometry.ts";
import { angles, normals, renderSolid, rotation, solidMesh, type M3, type Model3D } from "./solid3d.ts";

/**
 * Recognition of drawn solids (3D shapes) by fitting the clean school drawing of each solid to the ink
 * (no trained model). Each solid is a small parametric drawing: visible lines, and hidden lines that may
 * be drawn dashed, solid or left out. Curved solids (cylinder, cone, frustum, sphere, ellipsoid,
 * hemisphere) stand upright, seen a little from above: their round faces are ellipses. Polyhedra (cube,
 * square pyramid, tetrahedron) are any parallel projection; the hidden vertex is one inside the outline.
 *
 * The fit (Nelder-Mead on the parameters) minimises two distances: from every bit of ink to the drawing,
 * and from every visible line of the drawing to the ink. Missing hidden lines cost a little, so of two
 * equal fits the one that explains the ink with fewer missing lines wins.
 *
 * The fitted drawing is then lifted to a 3D model (solid3d.ts: kind, sizes, centre, yaw, pitch, roll), and the
 * clean drawing is that model's drawing: the whiteboard can edit the model and redraw it the same way.
 */

export interface SolidGeometry {
  readonly type: "solid";
  readonly solid: Shape3D;
  /** Lines of the clean drawing, each a polyline in the input's coordinates. */
  readonly visible: readonly (readonly Pt[])[];
  /** Hidden lines: drawn dashed in the clean drawing. */
  readonly hidden: readonly (readonly Pt[])[];
  /** The fitted parameters of the drawing (centre, radii, vertices...), named per solid. */
  readonly params: Readonly<Record<string, number>>;
  /** The solid in 3D: kind, sizes, centre and pose; `visible` and `hidden` are its drawing (renderSolid). */
  readonly model3d: Model3D;
}

export interface SolidHyp { readonly shape: Shape3D; readonly cost: number; readonly geometry: SolidGeometry }

/** One solid's drawing for parameters p: lines, sets of lines that may be hidden, and a prior cost. */
interface Drawing { readonly edges: Pt[][]; readonly variants: number[][]; readonly prior: number }
interface Model {
  readonly solid: Shape3D;
  readonly inits: (b: Box) => number[][];
  readonly steps: (b: Box) => number[];
  readonly draw: (p: number[]) => Drawing;
  readonly names: readonly string[];
  readonly clean?: (p: number[], snap: number) => number[];
  /** The 3D model of the fitted drawing; `hidden`: the indices of the edges hidden in the fit, or null when
   *  they are not drawn (then which corner is at the back is a guess: seen from above, as at school). */
  readonly to3d: (p: number[], hidden: ReadonlySet<number> | null) => Model3D;
}

const RAD = Math.PI / 180;
/** The tilt (degrees) that flattens a circle of radius r to an ellipse of half-height ry. */
const tilt = (ry: number, r: number) => Math.asin(Math.min(0.95, Math.abs(ry) / Math.max(Math.abs(r), 1e-9))) / RAD;
const upright = (solid: Model3D["solid"], center: Pt, dims: Record<string, number>, pitch: number): Model3D =>
  ({ solid, center, dims, yaw: 0, pitch, roll: 0, projection: "orthographic" });

const W = (b: Box) => Math.max(b.x1 - b.x0, 1e-9), H = (b: Box) => Math.max(b.y1 - b.y0, 1e-9);
const E = 16; // segments of a full ellipse
/** Only fit round solids above this share of smoothly bending ink, polyhedra below the other (curvedShare). */
export const CURVED_MIN = 0.1, STRAIGHT_MAX = 0.45;

/** Ellipse arc, angles in radians (screen: y down; 0..PI is the lower, front half). */
function arc(cx: number, cy: number, rx: number, ry: number, t0: number, t1: number, n: number): Pt[] {
  const k = Math.max(2, Math.round(n));
  return Array.from({ length: k + 1 }, (_, i) => {
    const t = t0 + ((t1 - t0) * i) / k;
    return { x: cx + rx * Math.cos(t), y: cy + ry * Math.sin(t) };
  });
}
const seg = (a: Pt, b: Pt): Pt[] => [a, b];
/** Cost of a flattening (ry / rx) outside what school drawings use. */
const flatPrior = (q: number) => Math.max(0, 0.08 - q) / 0.03 + Math.max(0, q - 0.55) / 0.08;
const sinAngle = (a: Pt, b: Pt) => Math.abs(a.x * b.y - a.y * b.x) / Math.max(Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y), 1e-9);

/* ------------------------------------------------------------------ curved solids */

const cylinder: Model = {
  solid: "cylinder",
  names: ["cx", "top", "bottom", "rx", "ry"],
  inits: (b) => { const ry = Math.min(0.25 * W(b), 0.2 * H(b)); return [[(b.x0 + b.x1) / 2, b.y0 + ry, b.y1 - ry, W(b) / 2, ry]]; },
  steps: (b) => [0.05 * W(b), 0.05 * H(b), 0.05 * H(b), 0.05 * W(b), 0.04 * W(b)],
  draw: ([cx, yt, yb, rx0, ry0]) => {
    const rx = Math.abs(rx0!), ry = Math.abs(ry0!), h = yb! - yt!;
    return {
      edges: [arc(cx!, yt!, rx, ry, 0, 2 * Math.PI, E), arc(cx!, yb!, rx, ry, 0, Math.PI, E / 2), arc(cx!, yb!, rx, ry, Math.PI, 2 * Math.PI, E / 2),
        seg({ x: cx! - rx, y: yt! }, { x: cx! - rx, y: yb! }), seg({ x: cx! + rx, y: yt! }, { x: cx! + rx, y: yb! })],
      variants: [[2]],
      prior: flatPrior(ry / Math.max(rx, 1e-9)) + Math.max(0, 0.35 * rx - h) / (0.1 * rx + 1e-9),
    };
  },
  to3d: ([cx, yt, yb, rx, ry]) => {
    const p = tilt(ry!, rx!);
    return upright("cylinder", { x: cx!, y: (yt! + yb!) / 2 }, { radius: Math.abs(rx!), height: Math.abs(yb! - yt!) / Math.cos(p * RAD) }, p);
  },
};

/** Tangent points from an apex (dx = 0, dy = h above the ellipse centre when h > 0) to an ellipse. */
function tangentAngle(rx: number, ry: number, h: number): number | null {
  if (Math.abs(h) <= ry * 1.02) return null;
  const ty = -(ry * ry) / h, tx = rx * Math.sqrt(1 - (ry * ry) / (h * h));
  return Math.atan2(ty / ry, tx / rx);
}

const cone: Model = {
  solid: "cone",
  names: ["cx", "apex", "base", "rx", "ry"],
  inits: (b) => {
    const ry = Math.min(0.25 * W(b), 0.2 * H(b)), cx = (b.x0 + b.x1) / 2;
    return [[cx, b.y0, b.y1 - ry, W(b) / 2, ry], [cx, b.y1, b.y0 + ry, W(b) / 2, ry]];
  },
  steps: (b) => [0.05 * W(b), 0.05 * H(b), 0.05 * H(b), 0.05 * W(b), 0.04 * W(b)],
  draw: ([cx, ya, yb, rx0, ry0]) => {
    const rx = Math.abs(rx0!), ry = Math.abs(ry0!), h = yb! - ya!; // h > 0: apex above the base
    const t = tangentAngle(rx, ry, h);
    const prior = flatPrior(ry / Math.max(rx, 1e-9)) + Math.max(0, 0.5 * rx - Math.abs(h)) / (0.1 * rx + 1e-9);
    if (t === null) return { edges: [arc(cx!, yb!, rx, ry, 0, 2 * Math.PI, E)], variants: [[]], prior: prior + 10 };
    const A = { x: cx!, y: ya! }, P = (a: number) => ({ x: cx! + rx * Math.cos(a), y: yb! + ry * Math.sin(a) });
    const sides = [seg(A, P(t)), seg(A, P(Math.PI - t))];
    // apex above: the front arc (through the bottom) is visible, the back one hidden; apex below: all of the rim
    const front = arc(cx!, yb!, rx, ry, t, Math.PI - t, E / 2), back = arc(cx!, yb!, rx, ry, Math.PI - t, 2 * Math.PI + t, E / 2);
    return { edges: [front, back, ...sides], variants: h > 0 ? [[1]] : [[]], prior };
  },
  // apex above: tilted toward the viewer; apex below: upside down, seen from above
  to3d: ([cx, ya, yb, rx, ry]) => {
    const p = tilt(ry!, rx!);
    return upright("cone", { x: cx!, y: (ya! + yb!) / 2 }, { radius: Math.abs(rx!), height: Math.abs(yb! - ya!) / Math.cos(p * RAD) }, yb! > ya! ? p : p - 180);
  },
};

const frustum: Model = {
  solid: "frustum",
  names: ["cx", "top", "bottom", "rTop", "rBottom", "flat"],
  inits: (b) => {
    const cx = (b.x0 + b.x1) / 2, w = W(b), q = 0.25;
    return [[cx, b.y0 + q * 0.33 * w, b.y1 - q * 0.5 * w, 0.33 * w, 0.5 * w, q], [cx, b.y0 + q * 0.5 * w, b.y1 - q * 0.33 * w, 0.5 * w, 0.33 * w, q]];
  },
  steps: (b) => [0.05 * W(b), 0.05 * H(b), 0.05 * H(b), 0.05 * W(b), 0.05 * W(b), 0.05],
  draw: ([cx, yt, yb, rt0, rb0, q0]) => {
    const rt = Math.abs(rt0!), rb = Math.abs(rb0!), q = Math.abs(q0!), h = yb! - yt!;
    const ratio = Math.min(rt, rb) / Math.max(rt, rb, 1e-9);
    return {
      edges: [arc(cx!, yt!, rt, q * rt, 0, 2 * Math.PI, E), arc(cx!, yb!, rb, q * rb, 0, Math.PI, E / 2), arc(cx!, yb!, rb, q * rb, Math.PI, 2 * Math.PI, E / 2),
        seg({ x: cx! - rt, y: yt! }, { x: cx! - rb, y: yb! }), seg({ x: cx! + rt, y: yt! }, { x: cx! + rb, y: yb! })],
      variants: [[2]],
      // not a cylinder (equal ends), not a cone (a point at one end)
      prior: flatPrior(q) + Math.max(0, ratio - 0.85) / 0.05 + Math.max(0, 0.25 - ratio) / 0.08 + Math.max(0, 0.3 * Math.max(rt, rb) - h) / (0.1 * rb + 1e-9),
    };
  },
  to3d: ([cx, yt, yb, rt, rb, q]) => {
    const p = tilt(q!, 1);
    return upright("frustum", { x: cx!, y: (yt! + yb!) / 2 }, { radiusTop: Math.abs(rt!), radiusBottom: Math.abs(rb!), height: Math.abs(yb! - yt!) / Math.cos(p * RAD) }, p);
  },
};

const sphere: Model = {
  solid: "sphere",
  names: ["cx", "cy", "r", "flat"],
  inits: (b) => [[(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, (W(b) + H(b)) / 4, 0.3]],
  steps: (b) => [0.04 * W(b), 0.04 * H(b), 0.04 * W(b), 0.06],
  draw: ([cx, cy, r0, q0]) => {
    const r = Math.abs(r0!), q = Math.abs(q0!);
    return {
      edges: [arc(cx!, cy!, r, r, 0, 2 * Math.PI, 20), arc(cx!, cy!, r, q * r, 0, Math.PI, E / 2), arc(cx!, cy!, r, q * r, Math.PI, 2 * Math.PI, E / 2)],
      variants: [[2]],
      prior: flatPrior(q),
    };
  },
  to3d: ([cx, cy, r, q]) => upright("sphere", { x: cx!, y: cy! }, { radius: Math.abs(r!) }, tilt(q!, 1)),
};

const ellipsoid: Model = {
  solid: "ellipsoid",
  names: ["cx", "cy", "rx", "ry", "flat"],
  inits: (b) => [[(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, W(b) / 2, H(b) / 2, 0.3]],
  steps: (b) => [0.04 * W(b), 0.04 * H(b), 0.04 * W(b), 0.04 * H(b), 0.06],
  draw: ([cx, cy, a0, b0, q0]) => {
    const a = Math.abs(a0!), b = Math.abs(b0!), q = Math.abs(q0!), e = q * Math.min(a, b);
    const ratio = Math.min(a, b) / Math.max(a, b, 1e-9);
    return {
      edges: [arc(cx!, cy!, a, b, 0, 2 * Math.PI, 20), arc(cx!, cy!, a, e, 0, Math.PI, E / 2), arc(cx!, cy!, a, e, Math.PI, 2 * Math.PI, E / 2)],
      variants: [[2]],
      prior: flatPrior(q) + Math.max(0, ratio - 0.84) / 0.04, // round: that is a sphere
    };
  },
  // the outline's half-height b is the vertical half-axis B foreshortened, plus the tilted equator
  to3d: ([cx, cy, a0, b0, q0]) => {
    const a = Math.abs(a0!), b = Math.abs(b0!), p = tilt(Math.abs(q0!) * Math.min(a, b), a), s = Math.sin(p * RAD);
    const B = Math.sqrt(Math.max(b * b - a * a * s * s, (0.05 * b) ** 2)) / Math.cos(p * RAD);
    return upright("ellipsoid", { x: cx!, y: cy! }, { radius: a, height: 2 * B }, p);
  },
};

/** Half a sphere: a dome on its flat face (up = true), or a bowl (the flat face on top, all of it visible). */
function hemisphere(up: boolean): Model {
  return {
    solid: "hemisphere",
    names: ["cx", "cy", "r", "flat"],
    inits: (b) => { const r = W(b) / 2, q = 0.3; return [[(b.x0 + b.x1) / 2, up ? b.y1 - q * r : b.y0 + q * r, r, q]]; },
    steps: (b) => [0.04 * W(b), 0.04 * H(b), 0.04 * W(b), 0.06],
    draw: ([cx, cy, r0, q0]) => {
      const r = Math.abs(r0!), q = Math.abs(q0!);
      const dome = up ? arc(cx!, cy!, r, r, Math.PI, 2 * Math.PI, 10) : arc(cx!, cy!, r, r, 0, Math.PI, 10);
      return {
        edges: [dome, arc(cx!, cy!, r, q * r, 0, Math.PI, E / 2), arc(cx!, cy!, r, q * r, Math.PI, 2 * Math.PI, E / 2)],
        variants: up ? [[2]] : [[]],
        prior: flatPrior(q),
      };
    },
    // the middle is halfway up the dome (cy is the centre of the flat face); a bowl is a dome upside down
    to3d: ([cx, cy, r0, q]) => {
      const r = Math.abs(r0!), p = tilt(q!, 1), up2 = (r / 2) * Math.cos(p * RAD);
      return upright("hemisphere", { x: cx!, y: up ? cy! - up2 : cy! + up2 }, { radius: r }, up ? p : p - 180);
    },
  };
}

/* ------------------------------------------------------------------ polyhedra */

/** Convex hull (monotone chain), counter-clockwise. */
function hull(ps: readonly Pt[]): Pt[] {
  const s = [...ps].sort((a, b) => a.x - b.x || a.y - b.y);
  const cr = (o: Pt, a: Pt, b: Pt) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lo: Pt[] = [], up: Pt[] = [];
  for (const p of s) { while (lo.length >= 2 && cr(lo[lo.length - 2]!, lo[lo.length - 1]!, p) <= 0) lo.pop(); lo.push(p); }
  for (const p of [...s].reverse()) { while (up.length >= 2 && cr(up[up.length - 2]!, up[up.length - 1]!, p) <= 0) up.pop(); up.push(p); }
  return [...lo.slice(0, -1), ...up.slice(0, -1)];
}
/** Whether p lies inside the hull by at least `margin`. */
function inside(p: Pt, h: readonly Pt[], margin: number): boolean {
  if (h.length < 3) return false;
  for (let i = 0; i < h.length; i++) {
    const a = h[i]!, b = h[(i + 1) % h.length]!, l = dist(a, b);
    if (l < 1e-6) continue; // (two copies of one point: no direction)
    if (((b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)) / l < margin) return false;
  }
  return true;
}
/** For each vertex inside the outline: the edges at it (a hidden vertex); plus "nothing hidden" when `none`
 *  (a pyramid seen from well above shows all its edges), last, so that on a tie the hidden vertex wins and the
 *  clean drawing shows its edges dashed, as at school. Without `none` (a cube), an inner vertex is always hidden. */
function hiddenVertexVariants(V: readonly Pt[], edges: readonly [number, number][], only?: readonly number[], none = false): number[][] {
  const h = hull(V), m = 0.02 * boxDiag(bbox(V));
  const out: number[][] = [];
  for (const v of only ?? V.map((_, i) => i))
    if (inside(V[v]!, h, m)) out.push(edges.map((e, i) => (e[0] === v || e[1] === v ? i : -1)).filter((i) => i >= 0));
  return none || !out.length ? [...out, []] : out;
}
const vec = (p: number[], i: number): Pt => ({ x: p[i]!, y: p[i + 1]! });
/** Snap a direction to horizontal or vertical when within `snap` radians. */
function snapVec(v: Pt, snap: number): Pt {
  const l = Math.hypot(v.x, v.y), a = Math.atan2(v.y, v.x);
  for (const k of [-Math.PI, -Math.PI / 2, 0, Math.PI / 2, Math.PI])
    if (Math.abs(a - k) < snap) return { x: l * Math.cos(k), y: l * Math.sin(k) };
  return v;
}

/** Starting points from a 3D model turned by `yaw`, seen a little from above, fitted into the ink's box. */
function projected(verts: readonly [number, number, number][], yaw: number, b: Box, pitch = 0.4): Pt[] {
  const ps = verts.map(([x, y, z]) => {
    const X = x * Math.cos(yaw) + z * Math.sin(yaw), Z = -x * Math.sin(yaw) + z * Math.cos(yaw);
    return { x: X, y: -(y * Math.cos(pitch) - Z * Math.sin(pitch)) };
  });
  const q = bbox(ps), sx = W(b) / Math.max(W(q), 1e-9), sy = H(b) / Math.max(H(q), 1e-9);
  return ps.map((p) => ({ x: b.x0 + (p.x - q.x0) * sx, y: b.y0 + (p.y - q.y0) * sy }));
}
const YAWS = [0.25, 0.75, 1.3];

const CUBE_EDGES: [number, number][] = [];
for (let v = 0; v < 8; v++) for (const bit of [1, 2, 4]) if (!(v & bit)) CUBE_EDGES.push([v, v | bit]);
const cubeVerts = (p: number[]): Pt[] => {
  const o = vec(p, 0), a = vec(p, 2), b = vec(p, 4), c = vec(p, 6);
  return Array.from({ length: 8 }, (_, v) => ({ x: o.x + (v & 1 ? a.x : 0) + (v & 2 ? b.x : 0) + (v & 4 ? c.x : 0), y: o.y + (v & 1 ? a.y : 0) + (v & 2 ? b.y : 0) + (v & 4 ? c.y : 0) }));
};

const cube: Model = {
  solid: "cube",
  names: ["ox", "oy", "ax", "ay", "bx", "by", "cx", "cy"],
  inits: (b) => {
    const w = W(b), h = H(b), dx = 0.32 * w, dy = 0.32 * h;
    return [
      [b.x0, b.y1, w - dx, 0, 0, -(h - dy), dx, -dy], // front face, back face up and to the right
      [b.x0 + dx, b.y1, w - dx, 0, 0, -(h - dy), -dx, -dy], // up and to the left
      ...YAWS.map((yaw) => {
        const V = projected(Array.from({ length: 8 }, (_, v) => [v & 1 ? 1 : -1, v & 2 ? 1 : -1, v & 4 ? 1 : -1] as [number, number, number]), yaw, b);
        return [V[0]!.x, V[0]!.y, V[1]!.x - V[0]!.x, V[1]!.y - V[0]!.y, V[2]!.x - V[0]!.x, V[2]!.y - V[0]!.y, V[4]!.x - V[0]!.x, V[4]!.y - V[0]!.y];
      }),
    ];
  },
  steps: (b) => [0.04 * W(b), 0.04 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b)],
  draw: (p) => {
    const V = cubeVerts(p), a = vec(p, 2), b = vec(p, 4), c = vec(p, 6);
    const ls = [a, b, c].map((v) => Math.hypot(v.x, v.y)).sort((x, y) => x - y);
    const flat = [sinAngle(a, b), sinAngle(b, c), sinAngle(a, c)].reduce((s, x) => s + Math.max(0, 0.25 - x) / 0.05, 0);
    return {
      edges: CUBE_EDGES.map(([i, j]) => seg(V[i]!, V[j]!)),
      variants: hiddenVertexVariants(V, CUBE_EDGES),
      prior: flat + Math.max(0, ls[2]! / Math.max(ls[0]!, 1e-9) - 3.5),
    };
  },
  clean: (p, snap) => {
    let a = snapVec(vec(p, 2), snap), b = snapVec(vec(p, 4), snap);
    const c = snapVec(vec(p, 6), snap);
    // a front face drawn face-on: a square
    const la = Math.hypot(a.x, a.y), lb = Math.hypot(b.x, b.y);
    if (Math.abs(a.x * b.x + a.y * b.y) < 1e-6 * la * lb + 1e-9 && Math.abs(la - lb) < 0.2 * Math.max(la, lb)) {
      const m = (la + lb) / 2;
      a = { x: (a.x / la) * m, y: (a.y / la) * m }; b = { x: (b.x / lb) * m, y: (b.y / lb) * m };
    }
    return [p[0]!, p[1]!, a.x, a.y, b.x, b.y, c.x, c.y];
  },
  // (both inner corners of a cube are drawn, solid or dashed: which is at the back is not in the ink)
  to3d: (p) => obliqueCube(p) ?? poseFit("cube", cubeVerts(p), CUBE_EDGES, null,
    [[0, 1, 2, 3, 4, 5, 6, 7], [0, 2, 1, 3, 4, 6, 5, 7]], ([e]) => ({ edge: e! }), 1),
};

// square pyramid: base corners o, o+a, o+a+b, o+b (0..3), apex 4
const PYR_EDGES: [number, number][] = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [1, 4], [2, 4], [3, 4]];
const pyrVerts = (p: number[]): Pt[] => {
  const o = vec(p, 0), a = vec(p, 2), b = vec(p, 4);
  return [o, { x: o.x + a.x, y: o.y + a.y }, { x: o.x + a.x + b.x, y: o.y + a.y + b.y }, { x: o.x + b.x, y: o.y + b.y }, vec(p, 6)];
};
const squarePyramid: Model = {
  solid: "square_pyramid",
  names: ["ox", "oy", "ax", "ay", "bx", "by", "apexX", "apexY"],
  inits: (b) => {
    const w = W(b), h = H(b), d = 0.3;
    return [
      [b.x0, b.y1, (1 - d) * w, 0, d * w, -d * h * 0.8, (b.x0 + b.x1) / 2, b.y0],
      [b.x0 + d * w, b.y1, (1 - d) * w, 0, -d * w, -d * h * 0.8, (b.x0 + b.x1) / 2, b.y0],
      // a deep base (seen more from above, or drawn in oblique projection)
      [b.x0, b.y1, 0.8 * w, 0, 0.2 * w, -0.5 * h, (b.x0 + b.x1) / 2, b.y0],
      [b.x0 + 0.2 * w, b.y1, 0.8 * w, 0, -0.2 * w, -0.5 * h, (b.x0 + b.x1) / 2, b.y0],
      [b.x0, b.y1, w, 0, 0, -0.5 * h, (b.x0 + b.x1) / 2, b.y0],
      // seen from well above: the apex inside the base (a square, or a diamond)
      [b.x0, b.y1, w, 0, 0, -h, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2],
      [(b.x0 + b.x1) / 2, b.y1, w / 2, -h / 2, -w / 2, -h / 2, (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2],
      ...YAWS.map((yaw) => {
        const V = projected([[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1], [0, 1, 0]], yaw, b);
        return [V[0]!.x, V[0]!.y, V[1]!.x - V[0]!.x, V[1]!.y - V[0]!.y, V[3]!.x - V[0]!.x, V[3]!.y - V[0]!.y, V[4]!.x, V[4]!.y];
      }),
    ];
  },
  steps: (b) => [0.04 * W(b), 0.04 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b)],
  draw: (p) => {
    const V = pyrVerts(p), a = vec(p, 2), b = vec(p, 4);
    const base = { x: V[0]!.x + (a.x + b.x) / 2, y: V[0]!.y + (a.y + b.y) / 2 };
    const size = Math.max(Math.hypot(a.x, a.y), Math.hypot(b.x, b.y));
    return {
      edges: PYR_EDGES.map(([i, j]) => seg(V[i]!, V[j]!)),
      variants: hiddenVertexVariants(V, PYR_EDGES, [0, 1, 2, 3], true),
      prior: Math.max(0, 0.15 - sinAngle(a, b)) / 0.04 + Math.max(0, 0.4 * size - dist(V[4]!, base)) / (0.1 * size + 1e-9),
    };
  },
  clean: (p, snap) => {
    const a = snapVec(vec(p, 2), snap), b = snapVec(vec(p, 4), snap);
    let ax = p[6]!;
    const mid = p[0]! + (a.x + b.x) / 2;
    if (Math.abs(ax - mid) < 0.06 * Math.max(Math.abs(a.x), Math.abs(b.x), 1e-9)) ax = mid; // apex right above the centre
    return [p[0]!, p[1]!, a.x, a.y, b.x, b.y, ax, p[7]!];
  },
  to3d: (p, hidden) => poseFit("square_pyramid", pyrVerts(p), PYR_EDGES, hidden,
    [[0, 1, 2, 3, 4], [0, 3, 2, 1, 4]], ([s, h]) => ({ base: s!, height: h! }), 2),
};

// tetrahedron: four free vertices, all six edges
const TET_EDGES: [number, number][] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
const tetVerts = (p: number[]): Pt[] => [0, 2, 4, 6].map((i) => vec(p, i));
/** Whether segments ab and cd cross (not at an end). */
function crosses(a: Pt, b: Pt, c: Pt, d: Pt): boolean {
  const o = (p: Pt, q: Pt, r: Pt) => Math.sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x));
  return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
}
const tetrahedron: Model = {
  solid: "triangular_pyramid",
  names: ["x0", "y0", "x1", "y1", "x2", "y2", "apexX", "apexY"],
  inits: (b) => {
    const w = W(b), h = H(b), cx = (b.x0 + b.x1) / 2;
    return [
      [b.x0, b.y1 - 0.2 * h, b.x0 + 0.4 * w, b.y1, b.x1, b.y1 - 0.25 * h, cx, b.y0], // base corner to the front
      [b.x0, b.y1, b.x1, b.y1, b.x0 + 0.6 * w, b.y1 - 0.3 * h, cx, b.y0], // base edge to the front
      ...YAWS.map((yaw) => projected([0, 1, 2].map((k) => [Math.cos((2 * Math.PI * k) / 3), -1, Math.sin((2 * Math.PI * k) / 3)] as [number, number, number]).concat([[0, 1, 0]]), yaw, b).flatMap((p) => [p.x, p.y])),
    ];
  },
  steps: (b) => [0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b), 0.05 * W(b), 0.05 * H(b)],
  draw: (p) => {
    const V = tetVerts(p);
    // four corners around the outside: one of the two crossing edges is hidden
    const variants = TET_EDGES.flatMap((e, i) => (TET_EDGES.some((f) => crosses(V[e[0]]!, V[e[1]]!, V[f[0]]!, V[f[1]]!)) ? [[i]] : []));
    variants.push(...hiddenVertexVariants(V, TET_EDGES, undefined, true));
    const area = Math.abs((V[1]!.x - V[0]!.x) * (V[2]!.y - V[0]!.y) - (V[1]!.y - V[0]!.y) * (V[2]!.x - V[0]!.x)) / 2;
    const all = bbox(V), A = Math.max(W(all) * H(all), 1e-9);
    const shortest = Math.min(...TET_EDGES.map(([i, j]) => dist(V[i]!, V[j]!))), D = boxDiag(all);
    return {
      edges: TET_EDGES.map(([i, j]) => seg(V[i]!, V[j]!)),
      variants,
      prior: Math.max(0, 0.06 - area / A) / 0.02 + Math.max(0, 0.15 * D - shortest) / (0.05 * D + 1e-9),
    };
  },
  clean: (p, snap) => {
    const out = [...p];
    // a nearly horizontal base edge becomes horizontal
    for (const [i, j] of [[0, 1], [1, 2], [2, 0]] as const) {
      const a = vec(p, 2 * i), b = vec(p, 2 * j);
      if (Math.abs(Math.atan2(b.y - a.y, Math.abs(b.x - a.x))) < snap) { const y = (a.y + b.y) / 2; out[2 * i + 1] = y; out[2 * j + 1] = y; }
    }
    return out;
  },
  // any vertex may be the apex, and the base may be seen mirrored
  to3d: (p, hidden) => poseFit("triangular_pyramid", tetVerts(p), TET_EDGES, hidden,
    [0, 1, 2, 3].flatMap((apex) => {
      const base = [0, 1, 2, 3].filter((k) => k !== apex);
      return [base, [...base].reverse()].map((b) => { const lab = [0, 0, 0, 0]; b.forEach((k, i) => { lab[k] = i; }); lab[apex] = 3; return lab; });
    }), ([s, h]) => ({ base: s!, height: h! }), 2),
};

/* ------------------------------------------------------------------ polyhedra in 3D */

/** A cube drawn the school's oblique way: one face square and upright (one edge vector within 10° of
 *  horizontal, one of vertical, about as long), the receding edges slanting. Its 3D model keeps that
 *  projection, upright and seen from above (the receding edges going up). */
function obliqueCube(p: number[]): Model3D | null {
  const vs = [vec(p, 2), vec(p, 4), vec(p, 6)];
  const ang = (v: Pt) => Math.abs(Math.atan2(v.y, v.x)) / RAD;
  const hz = vs.findIndex((v) => Math.min(ang(v), 180 - ang(v)) < 10), vt = vs.findIndex((v) => Math.abs(ang(v) - 90) < 10);
  if (hz < 0 || vt < 0 || hz === vt) return null;
  const k = 3 - hz - vt, r0 = vs[k]!, slant = Math.min(ang(r0), 180 - ang(r0));
  if (slant < 15 || slant > 75) return null;
  const lh = Math.hypot(vs[hz]!.x, vs[hz]!.y), lv = Math.hypot(vs[vt]!.x, vs[vt]!.y);
  if (Math.abs(lh - lv) > 0.15 * Math.max(lh, lv)) return null; // a narrow face: a cube turned, not oblique
  const edge = (lh + lv) / 2, r = r0.y < 0 ? r0 : { x: -r0.x, y: -r0.y }, o = vec(p, 0);
  return {
    solid: "cube", center: { x: o.x + (vs[0]!.x + vs[1]!.x + vs[2]!.x) / 2, y: o.y + (vs[0]!.y + vs[1]!.y + vs[2]!.y) / 2 },
    dims: { edge }, yaw: 0, pitch: 0, roll: 0, projection: "oblique",
    oblique: { angle: Math.atan2(-r.y, r.x) / RAD, depth: Math.hypot(r.x, r.y) / Math.max(edge, 1e-9) },
  };
}

/** The 24 turns of a cube onto itself (signed permutation matrices with determinant 1). */
const CUBE_TURNS: number[][] = [];
for (const perm of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
  for (let signs = 0; signs < 8; signs++) {
    const S = Array(9).fill(0);
    perm.forEach((j, i) => { S[3 * i + j] = signs & (1 << i) ? -1 : 1; });
    const det = S[0] * (S[4] * S[8] - S[5] * S[7]) - S[1] * (S[3] * S[8] - S[5] * S[6]) + S[2] * (S[3] * S[7] - S[4] * S[6]);
    if (det > 0) CUBE_TURNS.push(S);
  }
const mul3 = (A: M3, B: M3) => Array.from({ length: 9 }, (_, k) => A[3 * Math.floor(k / 3)]! * B[k % 3]! + A[3 * Math.floor(k / 3) + 1]! * B[3 + (k % 3)]! + A[3 * Math.floor(k / 3) + 2]! * B[6 + (k % 3)]!);
const wrap = (a: number, period: number) => a - period * Math.round(a / period);

/** The pose and sizes of a polyhedron whose drawing (orthographic) best matches the fitted vertices `V`, and
 *  hides the same edges. `labelings[l][k]`: the model's vertex for fitted vertex k (mirror images included). */
function poseFit(solid: "cube" | "square_pyramid" | "triangular_pyramid", V: readonly Pt[], edges: readonly [number, number][],
  hidden: ReadonlySet<number> | null, labelings: readonly number[][], sizes: (s: number[]) => Record<string, number>, nSizes: number): Model3D {
  const D = Math.max(boxDiag(bbox(V)), 1e-9), mx = V.reduce((s, v) => s + v.x, 0) / V.length, my = V.reduce((s, v) => s + v.y, 0) / V.length;
  // the faces at each model edge (the same for any sizes)
  const faces = solidMesh(solid, sizes([1, 1]))!.faces;
  const facesAt = (a: number, b: number) => faces.flatMap(({ idx }, f) => idx.some((v, k) => (v === a && idx[(k + 1) % idx.length] === b) || (v === b && idx[(k + 1) % idx.length] === a)) ? [f] : []);
  const edgeFaces = labelings.map((lab) => edges.map(([i, j]) => facesAt(lab[i]!, lab[j]!)));
  const cost = (x: number[], lab: readonly number[], l: number) => {
    const mesh = solidMesh(solid, sizes(x.slice(3).map(Math.exp)))!, R = rotation(x[0]!, x[1]!, x[2]!);
    const W = mesh.verts.map(([a, b, c]) => [R[0]! * a + R[1]! * b + R[2]! * c, R[3]! * a + R[4]! * b + R[5]! * c, R[6]! * a + R[7]! * b + R[8]! * c] as const);
    let px = 0, py = 0;
    lab.forEach((m) => { px += W[m]![0] / lab.length; py -= W[m]![1] / lab.length; });
    let res = 0;
    lab.forEach((m, k) => { res += (W[m]![0] - px - (V[k]!.x - mx)) ** 2 + (-W[m]![1] - py - (V[k]!.y - my)) ** 2; });
    // the drawn hidden edges must be hidden in the model (an edge is hidden when no face at it faces the viewer)
    let mismatch = 0;
    if (hidden) {
      const front = normals(W, mesh.faces).map((n) => n[2] > 1e-9 * Math.hypot(...n));
      edgeFaces[l]!.forEach((fs, n) => { if (!fs.some((f) => front[f]) !== hidden.has(n)) mismatch++; });
    }
    return res / (V.length * D * D) / 0.0004 + 0.5 * mismatch;
  };
  const s0 = Math.log(0.6 * D);
  const starts = labelings.flatMap((lab, l) => [-50, 0, 50].flatMap((yaw) => [-25, 25, 60].map((pitch) => ({ lab, l, x: [yaw, pitch, 0, ...Array(nSizes).fill(s0)] }))));
  const step = [20, 15, 10, ...Array(nSizes).fill(0.2)];
  const quick = starts.map(({ lab, l, x }) => ({ lab, l, ...nelderMead((y) => cost(y, lab, l), x, step, 50) })).sort((a, b) => a.v - b.v);
  const best = quick.slice(0, 2).map(({ lab, l, x }) => ({ lab, ...nelderMead((y) => cost(y, lab, l), x, step.map((v) => v * 0.3), 300) })).sort((a, b) => a.v - b.v)[0]!;
  const x = best.x, dims = sizes(x.slice(3).map(Math.exp));
  // where the model's middle is drawn: the fitted vertices' mean, less the model's drawn vertices' mean
  const mesh = solidMesh(solid, dims)!;
  let R: M3 = rotation(x[0]!, x[1]!, x[2]!);
  // without drawn hidden lines the drawing reads two ways (front and back swapped: a Necker cube); both have the
  // same lines, mirrored in depth: take the one seen from above (as the mirror x -> -x maps the solid onto itself)
  if (!hidden && R[7]! < 0) R = mul3(mul3([1, 0, 0, 0, 1, 0, 0, 0, -1], R), [-1, 0, 0, 0, 1, 0, 0, 0, 1]);
  let px = 0, py = 0;
  best.lab.forEach((m) => { const [a, b, c] = mesh.verts[m]!; px += (R[0]! * a + R[1]! * b + R[2]! * c) / best.lab.length; py -= (R[3]! * a + R[4]! * b + R[5]! * c) / best.lab.length; });
  // the simplest of the equal poses: a cube as upright as possible, a pyramid turned least
  let pose = angles(R);
  if (solid === "cube") {
    const score = (a: { yaw: number; pitch: number; roll: number }) => Math.abs(a.roll) + 0.1 * Math.abs(a.yaw) + 0.05 * Math.abs(a.pitch);
    for (const S of CUBE_TURNS) { const a = angles(mul3(R, S)); if (score(a) < score(pose)) pose = a; }
  } else pose = { ...pose, yaw: wrap(pose.yaw, solid === "square_pyramid" ? 90 : 120) };
  const r1 = (v: number) => Math.round(v * 10) / 10;
  return {
    solid, center: { x: r2(mx - px), y: r2(my - py) },
    dims: Object.fromEntries(Object.entries(dims).map(([k, v]) => [k, r1(v)])),
    yaw: r1(pose.yaw), pitch: r1(pose.pitch), roll: r1(pose.roll), projection: "orthographic",
  };
}

const CURVED: readonly Model[] = [cylinder, cone, frustum, sphere, ellipsoid, hemisphere(true), hemisphere(false)];
const STRAIGHT: readonly Model[] = [cube, squarePyramid, tetrahedron];

/** Share of the ink that bends smoothly (not straight, not a corner): round solids need some, polyhedra little. */
export function curvedShare(strokes: readonly (readonly Pt[])[], D: number): number {
  let curved = 0, n = 0;
  for (const s of strokes) {
    const len = pathLength(s);
    if (len < D / 15) continue;
    const ps = resample(s, Math.max(5, Math.round(len / (D / 40))));
    for (let i = 2; i < ps.length - 2; i++) {
      const a = Math.atan2(ps[i]!.y - ps[i - 2]!.y, ps[i]!.x - ps[i - 2]!.x), c = Math.atan2(ps[i + 2]!.y - ps[i]!.y, ps[i + 2]!.x - ps[i]!.x);
      const t = Math.abs(Math.atan2(Math.sin(c - a), Math.cos(c - a))) * 180 / Math.PI;
      n++;
      if (t >= 7 && t <= 60) curved++;
    }
  }
  return n ? curved / n : 0;
}

/* ------------------------------------------------------------------ fitting */

/** Distances from the ink, on a grid (bilinear), for "is there ink near this point of the drawing?". */
function distanceField(ink: readonly Pt[], b: Box, cap: number) {
  const G = 48, pad = 0.25 * Math.max(W(b), H(b));
  const x0 = b.x0 - pad, y0 = b.y0 - pad, sx = (W(b) + 2 * pad) / (G - 1), sy = (H(b) + 2 * pad) / (G - 1);
  const f = new Float64Array(G * G);
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const x = x0 + i * sx, y = y0 + j * sy;
    let m = cap;
    for (const p of ink) { const d = Math.hypot(p.x - x, p.y - y); if (d < m) m = d; }
    f[j * G + i] = m;
  }
  return (px: number, py: number): number => {
    const u = (px - x0) / sx, v = (py - y0) / sy;
    if (u < 0 || v < 0 || u > G - 1 || v > G - 1) return cap;
    const i = Math.min(G - 2, Math.floor(u)), j = Math.min(G - 2, Math.floor(v)), a = u - i, c = v - j;
    return (f[j * G + i]! * (1 - a) + f[j * G + i + 1]! * a) * (1 - c) + (f[(j + 1) * G + i]! * (1 - a) + f[(j + 1) * G + i + 1]! * a) * c;
  };
}

interface Fit { cost: number; variant: number[] }

/** Squared distance from (px, py) to segment ab. */
function segD2(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
  let t = l2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / l2 : 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const x = ax + t * dx - px, y = ay + t * dy - py;
  return x * x + y * y;
}

function evaluate(d: Drawing, ink: readonly Pt[], field: (x: number, y: number) => number, cap: number, scale: number): Fit {
  // ink -> drawing (a line whose box is farther than the nearest so far is skipped); no allocation in the loops
  const ne = d.edges.length, box = new Float64Array(4 * ne);
  for (let k = 0; k < ne; k++) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of d.edges[k]!) { if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x; if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y; }
    box[4 * k] = x0; box[4 * k + 1] = y0; box[4 * k + 2] = x1; box[4 * k + 3] = y1;
  }
  let inkSum = 0;
  for (const p of ink) {
    let m2 = cap * cap;
    for (let k = 0; k < ne; k++) {
      const dx = Math.max(box[4 * k]! - p.x, 0, p.x - box[4 * k + 2]!), dy = Math.max(box[4 * k + 1]! - p.y, 0, p.y - box[4 * k + 3]!);
      if (dx * dx + dy * dy >= m2) continue;
      const e = d.edges[k]!;
      for (let i = 1; i < e.length; i++) { const v = segD2(p.x, p.y, e[i - 1]!.x, e[i - 1]!.y, e[i]!.x, e[i]!.y); if (v < m2) m2 = v; }
    }
    inkSum += Math.sqrt(m2);
  }
  const inkTerm = inkSum / ink.length;
  // drawing -> ink, per line: samples about every scale / 20
  const step = scale / 20, far = 0.05 * scale;
  const per = d.edges.map((e) => {
    let len = 0, md = 0, miss = 0, n = 0;
    for (let i = 1; i < e.length; i++) {
      const a = e[i - 1]!, b = e[i]!, dx = b.x - a.x, dy = b.y - a.y, l = Math.sqrt(dx * dx + dy * dy);
      len += l;
      const k = Math.max(1, Math.ceil(l / step));
      for (let j = 0; j < k; j++) { const t = (j + 0.5) / k, v = field(a.x + dx * t, a.y + dy * t); md += v; if (v > far) miss++; n++; }
    }
    return { len, md: md / Math.max(n, 1), miss: miss / Math.max(n, 1) };
  });
  let best: Fit = { cost: Infinity, variant: [] };
  for (const v of d.variants) {
    let num = 0, den = 0, opt = 0;
    // a visible line that is not drawn costs (beyond its distance); a hidden line left out only a little
    let gone = 0;
    per.forEach((x, i) => {
      if (v.includes(i)) opt += 0.08 * Math.min(1, x.md / (0.06 * scale));
      else { num += x.len * x.md; den += x.len; gone += Math.max(0, x.miss - 0.3); }
    });
    const modelTerm = den > 0 ? num / den : cap;
    const cost = 0.5 * (inkTerm / scale) / 0.012 + 0.5 * (modelTerm / scale) / 0.012 + opt + 1.5 * gone;
    if (cost < best.cost) best = { cost, variant: v };
  }
  best.cost += d.prior;
  return best;
}

/** Nelder-Mead minimisation. */
function nelderMead(f: (x: number[]) => number, x0: number[], step: number[], iters: number): { x: number[]; v: number } {
  const n = x0.length;
  let pts = [x0, ...x0.map((_, i) => x0.map((v, j) => (i === j ? v + step[j]! : v)))].map((x) => ({ x, v: f(x) }));
  for (let it = 0; it < iters; it++) {
    pts.sort((a, b) => a.v - b.v);
    const c = Array.from({ length: n }, (_, j) => pts.slice(0, n).reduce((s, p) => s + p.x[j]!, 0) / n);
    const worst = pts[n]!;
    const at = (t: number) => c.map((v, j) => v + t * (worst.x[j]! - v));
    const r = at(-1), fr = f(r);
    if (fr < pts[0]!.v) {
      const e = at(-2), fe = f(e);
      pts[n] = fe < fr ? { x: e, v: fe } : { x: r, v: fr };
    } else if (fr < pts[n - 1]!.v) pts[n] = { x: r, v: fr };
    else {
      const k = at(fr < worst.v ? -0.5 : 0.5), fk = f(k);
      if (fk < Math.min(fr, worst.v)) pts[n] = { x: k, v: fk };
      else pts = pts.map((p, i) => (i === 0 ? p : { x: p.x.map((v, j) => pts[0]!.x[j]! + 0.5 * (v - pts[0]!.x[j]!)), v: 0 })).map((p, i) => (i === 0 ? p : { x: p.x, v: f(p.x) }));
    }
  }
  pts.sort((a, b) => a.v - b.v);
  return pts[0]!;
}

/** A 3D model with sizes and angles rounded for the output (0.1). */
const round3 = (m: Model3D): Model3D => {
  const r1 = (v: number) => Math.round(v * 10) / 10;
  return {
    ...m, center: { x: r1(m.center.x), y: r1(m.center.y) },
    dims: Object.fromEntries(Object.entries(m.dims).map(([k, v]) => [k, r1(v)])), yaw: r1(m.yaw), pitch: r1(m.pitch), roll: r1(m.roll),
    ...(m.oblique ? { oblique: { angle: r1(m.oblique.angle), depth: Math.round(m.oblique.depth * 100) / 100 } } : {}),
  };
};

const steep = (c: number) => c + Math.max(0, c - 2.2);

/** Share of the visible lines that lies inside the outline of the whole drawing (the lines that make it 3D). */
function interiorShare(edges: readonly Pt[][], hidden: ReadonlySet<number>, D: number): number {
  const h = hull(edges.flat()), m = 0.03 * D;
  let inner = 0, n = 0;
  edges.forEach((e, i) => {
    if (hidden.has(i)) return;
    for (const p of resample(e, Math.max(4, Math.ceil(pathLength(e) / (D / 40))))) { n++; if (inside(p, h, m)) inner++; }
  });
  return n ? inner / n : 0;
}

/** Every solid fitted to the ink (strokes in input coordinates), with its clean drawing. */
export function solidHyps(strokes: readonly (readonly Pt[])[], snap: number): SolidHyp[] {
  const all = strokes.flat();
  if (all.length < 4) return [];
  const b = bbox(all), D = boxDiag(b);
  if (D <= 0) return [];
  const scale = D / Math.SQRT2, cap = 0.12 * D;
  // the ink, evenly spaced: ~100 points for ink -> drawing, denser for the distance field
  const total = strokes.reduce((s, x) => s + pathLength(x), 0) || 1;
  const sample = (k: number) => strokes.flatMap((s) => (s.length < 2 ? [...s] : resample(s, Math.max(2, Math.round((k * pathLength(s)) / total)))));
  const ink = sample(40), field = distanceField(sample(160), b, cap);
  const out: SolidHyp[] = [];
  // a quick fit of every start, then the best few refined
  const share = curvedShare(strokes, D);
  const models = [...(share > CURVED_MIN ? CURVED : []), ...(share < STRAIGHT_MAX ? STRAIGHT : [])];
  const runs = models.flatMap((m) => {
    const f = (p: number[]) => evaluate(m.draw(p), ink, field, cap, scale).cost;
    return m.inits(b).map((x0) => ({ m, f, ...nelderMead(f, x0, m.steps(b), 14 * x0.length) }));
  }).sort((x, y) => x.v - y.v);
  // refine the best start of every solid, and the runner-up start of the best few
  const bestBy = new Map<Shape3D, { p: number[]; fit: Fit; model: Model }>();
  const seen = new Map<Shape3D, number>();
  for (const [i, run] of runs.entries()) {
    const k = seen.get(run.m.solid) ?? 0;
    seen.set(run.m.solid, k + 1);
    const r = k === 0 || (k === 1 && i < 6) ? nelderMead(run.f, run.x, run.m.steps(b).map((s) => s * 0.4), 24 * run.x.length) : run;
    const cur = bestBy.get(run.m.solid);
    if (!cur || r.v < cur.fit.cost) bestBy.set(run.m.solid, { p: r.x, fit: evaluate(run.m.draw(r.x), ink, field, cap, scale), model: run.m });
  }
  for (const [solid, { p, model }] of bestBy) {
    const q = model.clean ? model.clean(p, snap) : p;
    const fit = evaluate(model.draw(q), ink, field, cap, scale);
    const keep = fit.cost <= bestBy.get(solid)!.fit.cost + 0.4 ? { q, fit } : { q: p, fit: bestBy.get(solid)!.fit };
    const d = model.draw(keep.q);
    const hidden = new Set(keep.fit.variant);
    // are the hidden lines drawn (dashed or not)? then they tell which corner is at the back
    const hiddenDrawn = hidden.size > 0 && [...hidden].reduce((s, i) => {
      const e = d.edges[i]!, ps = resample(e, 12);
      return s + ps.filter((q) => field(q.x, q.y) < 0.05 * scale).length / ps.length;
    }, 0) / hidden.size > 0.5;
    const m3 = round3(model.to3d(keep.q, hiddenDrawn ? hidden : null)), drawn = renderSolid(m3);
    const flatLook = solid === "cone" || solid === "hemisphere" ? 0 : Math.max(0, 0.15 - interiorShare(d.edges, hidden, D)) / 0.04;
    out.push({
      shape: solid,
      // a solid is a little less likely than a flat shape that fits as well; one without visible lines
      // inside its outline is its outline (a flat shape) to anyone
      // with 5 to 8 free parameters a solid also fits rough ink somewhat: a rough fit counts double
      cost: steep(keep.fit.cost + 0.3 + Math.min(4, flatLook)),
      geometry: {
        type: "solid", solid,
        visible: drawn.visible.map((e) => e.map(rp)),
        hidden: drawn.hidden.map((e) => e.map(rp)),
        // radii and flattening are fitted with a free sign
        params: Object.fromEntries(model.names.map((n, i) => [n, r2(/^r|flat/.test(n) ? Math.abs(keep.q[i]!) : keep.q[i]!)])),
        model3d: m3,
      },
    });
  }
  return out;
}
