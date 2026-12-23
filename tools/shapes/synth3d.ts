/**
 * Synthetic hand-drawn solids (3D shapes) for testing src/shapes/solids.ts. Polyhedra are real 3D
 * models (cube, square pyramid, tetrahedron) turned at random and seen a little from above, or drawn
 * in the school's oblique projection (front face flat, depth at an angle); an edge is hidden when
 * both its faces turn away. Curved solids stand upright with their round faces as ellipses.
 * Hidden lines are drawn dashed, left out, or (sometimes) drawn solid, as on a real board.
 *
 * Like synth.ts this checks the geometry; it is no measure of real drawings (docs/plan-shape-recognition.md).
 */
import type { Stroke } from "../../src/contract/ink.ts";
import type { Shape3D } from "../../src/shapes/catalog.ts";
import { densify, handDrawn, pick, segment, U, type Rng } from "./synth.ts";

type P = { x: number; y: number };
type V3 = [number, number, number];
type Hidden = "dashed" | "omit" | "solid";

/** A line of the clean drawing: dashed hidden lines become several short strokes. */
function strokesOf(line: P[], hidden: boolean, mode: Hidden, size: number, r: Rng): P[][] {
  if (hidden && mode === "omit") return [];
  const dense = densify(line, size / 80);
  if (!hidden || mode === "solid") return [handDrawn(dense, size, r, false)];
  const dash = size * U(r, 0.035, 0.07), gap = size * U(r, 0.025, 0.05);
  const out: P[][] = [];
  let acc = 0, cur: P[] = [], on = true;
  for (let i = 0; i < dense.length; i++) {
    if (i) acc += Math.hypot(dense[i]!.x - dense[i - 1]!.x, dense[i]!.y - dense[i - 1]!.y);
    if (on) cur.push(dense[i]!);
    if (acc >= (on ? dash : gap)) {
      if (on && cur.length >= 2) out.push(handDrawn(cur, size, r, false));
      cur = []; acc = 0; on = !on;
    }
  }
  if (on && cur.length >= 2) out.push(handDrawn(cur, size, r, false));
  return out;
}

function arc(cx: number, cy: number, rx: number, ry: number, t0: number, t1: number): P[] {
  const k = Math.max(8, Math.round(Math.abs(t1 - t0) * 12));
  return Array.from({ length: k + 1 }, (_, i) => { const t = t0 + ((t1 - t0) * i) / k; return { x: cx + rx * Math.cos(t), y: cy + ry * Math.sin(t) }; });
}

/** Polyhedron: vertices, faces (vertex lists); returns its edges with "hidden" for this view. */
function polyhedron(verts: V3[], faces: number[][], r: Rng, oblique: boolean): { a: P; b: P; hidden: boolean }[] {
  const c = verts.reduce((s, v) => [s[0] + v[0] / verts.length, s[1] + v[1] / verts.length, s[2] + v[2] / verts.length] as V3, [0, 0, 0] as V3);
  let proj: (v: V3) => P, toward: (n: V3) => boolean;
  if (oblique) {
    // cabinet / cavalier: x right, y up, depth z away at an angle
    const k = U(r, 0.35, 0.65), al = U(r, 0.45, 1.0) * (r() < 0.5 ? 1 : -1);
    const d = { x: k * Math.cos(al), y: k * Math.sin(Math.abs(al)) };
    proj = (v) => ({ x: v[0] + v[2] * d.x * Math.sign(al), y: -(v[1] + v[2] * d.y) });
    // the view direction of this projection: (dx, dy, -1) (looking along -z through the depth axis, from above)
    const view: V3 = [d.x * Math.sign(al), d.y, -1];
    toward = (n) => n[0] * view[0] + n[1] * view[1] + n[2] * view[2] < -1e-9;
  } else {
    const yaw = U(r, 0, 2 * Math.PI), pitch = U(r, 0.18, 0.6);
    const rot = (v: V3): V3 => {
      const x = v[0] * Math.cos(yaw) + v[2] * Math.sin(yaw), z = -v[0] * Math.sin(yaw) + v[2] * Math.cos(yaw), y = v[1];
      return [x, y * Math.cos(pitch) - z * Math.sin(pitch), y * Math.sin(pitch) + z * Math.cos(pitch)];
    };
    proj = (v) => { const q = rot(v); return { x: q[0], y: -q[1] }; };
    toward = (n) => rot(n)[2] > 1e-9;
  }
  const front = faces.map((f) => {
    const [a, b, d] = [verts[f[0]!]!, verts[f[1]!]!, verts[f[2]!]!];
    const u: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w: V3 = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let n: V3 = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const m = f.reduce((s, i) => [s[0] + verts[i]![0] / f.length, s[1] + verts[i]![1] / f.length, s[2] + verts[i]![2] / f.length] as V3, [0, 0, 0] as V3);
    if (n[0] * (m[0] - c[0]) + n[1] * (m[1] - c[1]) + n[2] * (m[2] - c[2]) < 0) n = [-n[0], -n[1], -n[2]];
    return toward(n);
  });
  const edges = new Map<string, { i: number; j: number; vis: boolean }>();
  faces.forEach((f, fi) => f.forEach((v, k) => {
    const w = f[(k + 1) % f.length]!, key = v < w ? `${v}-${w}` : `${w}-${v}`;
    const e = edges.get(key) ?? { i: v, j: w, vis: false };
    e.vis ||= front[fi]!;
    edges.set(key, e);
  }));
  return [...edges.values()].map((e) => ({ a: proj(verts[e.i]!), b: proj(verts[e.j]!), hidden: !e.vis }));
}

/** Whether a projected corner lies (nearly) on an edge it does not belong to, or two corners coincide. */
function degenerate(es: { a: P; b: P }[]): boolean {
  const pts = es.flatMap((e) => [e.a, e.b]);
  const size = Math.max(...pts.map((p) => p.x)) - Math.min(...pts.map((p) => p.x)) + Math.max(...pts.map((p) => p.y)) - Math.min(...pts.map((p) => p.y));
  const same = (p: P, q: P) => Math.hypot(p.x - q.x, p.y - q.y) < 1e-6;
  for (const p of pts) for (const e of es) {
    if (same(p, e.a) || same(p, e.b)) continue;
    const dx = e.b.x - e.a.x, dy = e.b.y - e.a.y, l2 = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((p.x - e.a.x) * dx + (p.y - e.a.y) * dy) / l2));
    if (Math.hypot(p.x - e.a.x - t * dx, p.y - e.a.y - t * dy) < 0.06 * size) return true;
  }
  return false;
}

/** Strokes of one synthetic drawing of a solid. */
export function synth3d(kind: Shape3D, r: Rng): Stroke[] {
  const size = U(r, 120, 420), c = { x: U(r, 250, 750), y: U(r, 250, 750) }, tilt = r() < 0.5 ? 0 : U(r, -0.06, 0.06);
  const mode: Hidden = pick(r, ["dashed", "dashed", "dashed", "omit", "omit", "solid"] as const);
  const lines: { pts: P[]; hidden: boolean }[] = [];
  const add = (pts: P[], hidden = false) => lines.push({ pts, hidden });
  switch (kind) {
    case "cube": case "square_pyramid": case "triangular_pyramid": {
      let verts: V3[], faces: number[][];
      if (kind === "cube") {
        const s = [1, U(r, 0.85, 1.15), U(r, 0.85, 1.15)];
        verts = Array.from({ length: 8 }, (_, v) => [(v & 1 ? 1 : -1) * s[0]!, (v & 2 ? 1 : -1) * s[1]!, (v & 4 ? 1 : -1) * s[2]!] as V3);
        faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
      } else if (kind === "square_pyramid") {
        const h = U(r, 1.2, 2.4);
        verts = [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1], [0, h - 1, 0]];
        faces = [[0, 1, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
      } else {
        const h = U(r, 1.3, 2.3);
        verts = [0, 1, 2].map((k) => [Math.cos((2 * Math.PI * k) / 3 + 0.3), -1, Math.sin((2 * Math.PI * k) / 3 + 0.3)] as V3);
        verts.push([0, h - 1, 0]);
        faces = [[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
      }
      // a view where a corner lands on an edge (a tetrahedron seen as a triangle) is not how anyone draws it
      let es = polyhedron(verts, faces, r, kind === "cube" ? r() < 0.5 : r() < 0.25);
      // and at least two faces in view (one face alone is a flat triangle or square to anyone)
      const enough = kind === "cube" ? 7 : 5;
      for (let tries = 0; tries < 30 && (degenerate(es) || es.filter((e) => !e.hidden).length < enough); tries++) es = polyhedron(verts, faces, r, kind === "cube" ? r() < 0.5 : r() < 0.25);
      const all = es.flatMap((e) => [e.a, e.b]);
      const x0 = Math.min(...all.map((p) => p.x)), x1 = Math.max(...all.map((p) => p.x)), y0 = Math.min(...all.map((p) => p.y)), y1 = Math.max(...all.map((p) => p.y));
      const k = size / Math.max(x1 - x0, y1 - y0);
      const T = (p: P) => ({ x: c.x + (p.x - (x0 + x1) / 2) * k, y: c.y + (p.y - (y0 + y1) / 2) * k });
      for (const e of es) add([T(e.a), T(e.b)], e.hidden);
      break;
    }
    case "cylinder": case "cone": case "frustum": {
      const rx = (size / 2) * U(r, 0.55, 1), q = U(r, 0.15, 0.45), h = rx * U(r, 1.0, 2.6);
      const yt = c.y - h / 2, yb = c.y + h / 2;
      if (kind === "cylinder") {
        add(arc(c.x, yt, rx, q * rx, 0, 2 * Math.PI)); add(arc(c.x, yb, rx, q * rx, 0, Math.PI)); add(arc(c.x, yb, rx, q * rx, Math.PI, 2 * Math.PI), true);
        add([{ x: c.x - rx, y: yt }, { x: c.x - rx, y: yb }]); add([{ x: c.x + rx, y: yt }, { x: c.x + rx, y: yb }]);
      } else if (kind === "cone") {
        const up = r() < 0.85, ry = q * rx;
        const by = up ? yb : yt, ay = up ? yt : yb, hh = by - ay;
        const ty = -(ry * ry) / hh, tx = rx * Math.sqrt(Math.max(0, 1 - (ry * ry) / (hh * hh))), t = Math.atan2(ty / ry, tx / rx);
        add(arc(c.x, by, rx, ry, t, Math.PI - t)); add(arc(c.x, by, rx, ry, Math.PI - t, 2 * Math.PI + t), up);
        add([{ x: c.x, y: ay }, { x: c.x + tx, y: by + ty }]); add([{ x: c.x, y: ay }, { x: c.x - tx, y: by + ty }]);
      } else {
        const ratio = U(r, 0.4, 0.75), pud = r() < 0.7, rt = pud ? rx * ratio : rx, rb = pud ? rx : rx * ratio;
        add(arc(c.x, yt, rt, q * rt, 0, 2 * Math.PI)); add(arc(c.x, yb, rb, q * rb, 0, Math.PI)); add(arc(c.x, yb, rb, q * rb, Math.PI, 2 * Math.PI), true);
        add([{ x: c.x - rt, y: yt }, { x: c.x - rb, y: yb }]); add([{ x: c.x + rt, y: yt }, { x: c.x + rb, y: yb }]);
      }
      break;
    }
    case "sphere": case "ellipsoid": {
      const R = size / 2, ratio = kind === "sphere" ? U(r, 0.92, 1) : U(r, 0.45, 0.75), tall = r() < 0.5;
      const a = kind === "ellipsoid" && tall ? R * ratio : R, b = kind === "ellipsoid" && !tall ? R * ratio : R, e = U(r, 0.15, 0.4) * Math.min(a, b);
      add(arc(c.x, c.y, a, b, 0, 2 * Math.PI)); add(arc(c.x, c.y, a, e, 0, Math.PI)); add(arc(c.x, c.y, a, e, Math.PI, 2 * Math.PI), true);
      break;
    }
    case "hemisphere": {
      const R = size / 2, q = U(r, 0.15, 0.45), up = r() < 0.75;
      if (up) { add(arc(c.x, c.y + R / 3, R, R, Math.PI, 2 * Math.PI)); add(arc(c.x, c.y + R / 3, R, q * R, 0, Math.PI)); add(arc(c.x, c.y + R / 3, R, q * R, Math.PI, 2 * Math.PI), true); }
      else { add(arc(c.x, c.y - R / 3, R, R, 0, Math.PI)); add(arc(c.x, c.y - R / 3, R, q * R, 0, 2 * Math.PI)); }
      break;
    }
  }
  const rot = (p: P): P => ({ x: c.x + (p.x - c.x) * Math.cos(tilt) - (p.y - c.y) * Math.sin(tilt), y: c.y + (p.x - c.x) * Math.sin(tilt) + (p.y - c.y) * Math.cos(tilt) });
  const strokes = lines.flatMap((l) => strokesOf(l.pts.map(rot), l.hidden, mode, size, r)).map((s) => (r() < 0.4 ? s.reverse() : s));
  // the order of drawing varies
  for (let i = strokes.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [strokes[i], strokes[j]] = [strokes[j]!, strokes[i]!]; }
  let t = 0;
  return strokes.filter((s) => s.length >= 2).map((s, i) => ({ id: `s${i}`, points: s.map((p) => ({ x: Math.round(p.x * 10) / 10, y: Math.round(p.y * 10) / 10, t: (t += 8) })) }));
}
