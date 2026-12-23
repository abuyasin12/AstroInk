/**
 * Solids as 3D models: kind, sizes, centre and pose, and their clean school drawing (visible lines, and
 * hidden lines to draw dashed). No dependencies and no imports: the Whiteboard app loads this same module
 * (served as /solid3d.js) to redraw a recognised solid after its attributes are edited (turned, tilted,
 * resized), so that AsterInk and the board always draw a solid alike.
 *
 * Coordinates: those of the drawing (x right, y down, in the ink's units). In 3D: x right, y up, z toward
 * the viewer. A solid stands upright in its own coordinates, its axis on the y-axis and its middle at the
 * origin; it is turned by `yaw` about its vertical axis, then tilted by `pitch` about the horizontal axis
 * (positive: the top toward the viewer, so seen from above; 180 + p: upside down, seen from above), then
 * turned by `roll` in the plane of the drawing (counter-clockwise). Angles in degrees.
 *
 * Projection: parallel. "orthographic" (looking along z), or "oblique" (the school's cavalier/cabinet
 * drawing: the front face true to shape, the receding axis drawn at `oblique.angle` degrees and shortened
 * by `oblique.depth`, e.g. 45 and 0.5).
 *
 * Cross-sections (`sections`): a plane through three points of the solid, kept in the solid's own coordinates
 * as fractions of its half sizes (see `extent`), so that a section turns and grows with the solid.
 * `pickPoint` finds such a point under a click; `renderSolid` draws each section (fill, and its edges visible
 * or hidden); `sectionOf` gives its corners and area.
 */

export type SolidKind =
  | "cube" | "square_pyramid" | "triangular_pyramid"
  | "cylinder" | "cone" | "frustum"
  | "sphere" | "hemisphere" | "ellipsoid";

export interface Pt2 { readonly x: number; readonly y: number }

export interface Model3D {
  readonly solid: SolidKind;
  /** Where the middle of the solid (halfway along its axis) is drawn. */
  readonly center: Pt2;
  /** Sizes, per solid: see DIMS. Lengths in the drawing's units. */
  readonly dims: Readonly<Record<string, number>>;
  readonly yaw: number;
  readonly pitch: number;
  readonly roll: number;
  readonly projection: "orthographic" | "oblique";
  readonly oblique?: { readonly angle: number; readonly depth: number };
  /** Planes through the solid, each through three points (own coordinates / extent: about -1..1). */
  readonly sections?: readonly Section[];
}

export interface Section { readonly points: readonly (readonly [number, number, number])[] }

/** The sizes of each solid. A pyramid's base is a square or an equilateral triangle, its apex above the middle;
 *  a hemisphere is a dome on its flat face (upside down: a bowl); an ellipsoid is round seen from above. */
export const DIMS: Readonly<Record<SolidKind, readonly string[]>> = {
  cube: ["edge"],
  square_pyramid: ["base", "height"],
  triangular_pyramid: ["base", "height"],
  cylinder: ["radius", "height"],
  cone: ["radius", "height"],
  frustum: ["radiusTop", "radiusBottom", "height"],
  sphere: ["radius"],
  hemisphere: ["radius"],
  ellipsoid: ["radius", "height"],
};
/** Dutch names of the sizes and angles, for an editor. */
export const NAMES_NL: Readonly<Record<string, string>> = {
  edge: "ribbe", base: "grondzijde", height: "hoogte", radius: "straal", radiusTop: "straal boven",
  radiusBottom: "straal onder", yaw: "draaiing", pitch: "kanteling", roll: "scheefstand",
};

/* ------------------------------------------------------------------ rotations */

/** A 3x3 matrix, row-major. */
export type M3 = readonly number[];
type V3 = readonly [number, number, number];
const RAD = Math.PI / 180;

const mul = (A: M3, B: M3): number[] => {
  const C: number[] = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C.push(A[3 * i]! * B[j]! + A[3 * i + 1]! * B[3 + j]! + A[3 * i + 2]! * B[6 + j]!);
  return C;
};
const apply = (A: M3, v: V3): V3 => [
  A[0]! * v[0] + A[1]! * v[1] + A[2]! * v[2], A[3]! * v[0] + A[4]! * v[1] + A[5]! * v[2], A[6]! * v[0] + A[7]! * v[1] + A[8]! * v[2]];
const transpose = (A: M3): number[] => [A[0]!, A[3]!, A[6]!, A[1]!, A[4]!, A[7]!, A[2]!, A[5]!, A[8]!];

/** The pose as a matrix: roll · pitch · yaw (yaw first). */
export function rotation(yaw: number, pitch: number, roll: number): number[] {
  const a = yaw * RAD, b = pitch * RAD, c = roll * RAD;
  const Ry = [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
  const Rx = [1, 0, 0, 0, Math.cos(b), -Math.sin(b), 0, Math.sin(b), Math.cos(b)];
  const Rz = [Math.cos(c), -Math.sin(c), 0, Math.sin(c), Math.cos(c), 0, 0, 0, 1];
  return mul(Rz, mul(Rx, Ry));
}

/** Yaw, pitch (-90..90) and roll of a rotation matrix. */
export function angles(R: M3): { yaw: number; pitch: number; roll: number } {
  const b = Math.asin(Math.max(-1, Math.min(1, R[7]!)));
  const a = Math.atan2(-R[6]!, R[8]!);
  const XY = mul(rotation(0, b / RAD, 0), rotation(a / RAD, 0, 0));
  const Z = mul(R, transpose(XY));
  return { yaw: a / RAD, pitch: b / RAD, roll: Math.atan2(Z[3]!, Z[0]!) / RAD };
}

/* ------------------------------------------------------------------ projection */

/** Direction toward the viewer, and the drawing of a 3D point (relative to the centre). */
function camera(m: Model3D) {
  if (m.projection === "oblique") {
    const d = m.oblique?.depth ?? 0.5, t = (m.oblique?.angle ?? 45) * RAD, dx = d * Math.cos(t), dy = d * Math.sin(t);
    return { view: [dx, dy, 1] as V3, draw: (p: V3): Pt2 => ({ x: m.center.x + p[0] - dx * p[2], y: m.center.y - p[1] + dy * p[2] }) };
  }
  return { view: [0, 0, 1] as V3, draw: (p: V3): Pt2 => ({ x: m.center.x + p[0], y: m.center.y - p[1] }) };
}
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const round = (p: Pt2): Pt2 => ({ x: Math.round(p.x * 100) / 100, y: Math.round(p.y * 100) / 100 });
const dim = (m: Model3D, k: string) => Math.abs(m.dims[k] ?? 0);

/* ------------------------------------------------------------------ polyhedra and solids of revolution */

/** A solid with flat faces, in its own coordinates. `smooth` faces are facets of a curved side: the edges
 *  between two of them are only drawn where they form the outline. */
export interface Mesh {
  readonly verts: readonly V3[];
  readonly faces: readonly { readonly idx: readonly number[]; readonly smooth: boolean }[];
}

const RING = 64;

/** The mesh of a polyhedron or a solid of revolution; null for the round solids (sphere, hemisphere, ellipsoid). */
export function solidMesh(solid: SolidKind, dims: Readonly<Record<string, number>>): Mesh | null {
  const d = (k: string) => Math.abs(dims[k] ?? 0);
  if (solid === "cube") {
    const e = d("edge") / 2;
    const verts = Array.from({ length: 8 }, (_, v) => [v & 1 ? e : -e, v & 2 ? e : -e, v & 4 ? e : -e] as V3);
    const faces = [];
    for (const [k, o1, o2] of [[1, 2, 4], [2, 1, 4], [4, 1, 2]] as const)
      for (const s of [0, k]) faces.push({ idx: [s, s | o1, s | o1 | o2, s | o2], smooth: false });
    return { verts, faces };
  }
  if (solid === "square_pyramid") {
    const s = d("base") / 2, h = d("height") / 2;
    return {
      verts: [[-s, -h, -s], [s, -h, -s], [s, -h, s], [-s, -h, s], [0, h, 0]],
      faces: [{ idx: [0, 1, 2, 3], smooth: false }, ...[0, 1, 2, 3].map((i) => ({ idx: [i, (i + 1) % 4, 4], smooth: false }))],
    };
  }
  if (solid === "triangular_pyramid") {
    const r = d("base") / Math.sqrt(3), h = d("height") / 2;
    const verts: V3[] = [0, 1, 2].map((k) => { const t = (-90 + 120 * k) * RAD; return [r * Math.cos(t), -h, r * Math.sin(t)] as V3; });
    verts.push([0, h, 0]);
    return { verts, faces: [{ idx: [0, 1, 2], smooth: false }, ...[0, 1, 2].map((i) => ({ idx: [i, (i + 1) % 3, 3], smooth: false }))] };
  }
  if (solid === "cylinder" || solid === "cone" || solid === "frustum") {
    const h = d("height") / 2;
    const rt = solid === "cylinder" ? d("radius") : solid === "cone" ? 0 : d("radiusTop");
    const rb = solid === "cylinder" || solid === "cone" ? d("radius") : d("radiusBottom");
    const verts: V3[] = [];
    const ring = (r: number, y: number) => {
      if (r <= 1e-9) { verts.push([0, y, 0]); return [verts.length - 1]; }
      return Array.from({ length: RING }, (_, i) => { const t = (2 * Math.PI * i) / RING; verts.push([r * Math.cos(t), y, r * Math.sin(t)]); return verts.length - 1; });
    };
    const top = ring(rt, h), bot = ring(rb, -h);
    const faces: { idx: number[]; smooth: boolean }[] = [];
    for (let i = 0; i < RING; i++) {
      const j = (i + 1) % RING;
      const idx = [bot[i % bot.length]!, bot[j % bot.length]!, top[j % top.length]!, top[i % top.length]!];
      faces.push({ idx: idx.filter((v, k) => idx.indexOf(v) === k), smooth: true });
    }
    if (top.length > 1) faces.push({ idx: top, smooth: false });
    if (bot.length > 1) faces.push({ idx: bot, smooth: false });
    return { verts, faces };
  }
  return null;
}

/** Outward normal of a face (Newell), turned outward by the mesh's middle (all solids are convex). */
export function normals(world: readonly V3[], faces: Mesh["faces"]): V3[] {
  const c = world.reduce<[number, number, number]>((s, p) => [s[0] + p[0] / world.length, s[1] + p[1] / world.length, s[2] + p[2] / world.length], [0, 0, 0]);
  return faces.map(({ idx }) => {
    let nx = 0, ny = 0, nz = 0, fx = 0, fy = 0, fz = 0;
    idx.forEach((i, k) => {
      const a = world[i]!, b = world[idx[(k + 1) % idx.length]!]!;
      nx += (a[1] - b[1]) * (a[2] + b[2]); ny += (a[2] - b[2]) * (a[0] + b[0]); nz += (a[0] - b[0]) * (a[1] + b[1]);
      fx += a[0] / idx.length; fy += a[1] / idx.length; fz += a[2] / idx.length;
    });
    const out = nx * (fx - c[0]) + ny * (fy - c[1]) + nz * (fz - c[2]);
    return out < 0 ? [-nx, -ny, -nz] as V3 : [nx, ny, nz] as V3;
  });
}

/** Per edge of a mesh: whether it is drawn, and hidden or not. */
export function meshEdges(mesh: Mesh, R: M3, view: V3): { a: number; b: number; hidden: boolean }[] {
  const world = mesh.verts.map((v) => apply(R, v));
  const front = normals(world, mesh.faces).map((n) => dot(n, view) > 1e-9 * Math.hypot(...n));
  const byEdge = new Map<string, { a: number; b: number; faces: number[] }>();
  mesh.faces.forEach(({ idx }, f) => idx.forEach((a, k) => {
    const b = idx[(k + 1) % idx.length]!, key = a < b ? `${a},${b}` : `${b},${a}`;
    const e = byEdge.get(key) ?? { a: Math.min(a, b), b: Math.max(a, b), faces: [] };
    e.faces.push(f);
    byEdge.set(key, e);
  }));
  const out: { a: number; b: number; hidden: boolean }[] = [];
  for (const { a, b, faces } of byEdge.values()) {
    const anyFront = faces.some((f) => front[f]);
    if (faces.every((f) => mesh.faces[f]!.smooth)) { if (anyFront && !faces.every((f) => front[f])) out.push({ a, b, hidden: false }); }
    else out.push({ a, b, hidden: !anyFront });
  }
  return out;
}

/** Segments (vertex pairs) joined into polylines. */
function chain(segs: readonly (readonly [number, number])[]): number[][] {
  const adj = new Map<number, number[]>();
  for (const [a, b] of segs) { adj.set(a, [...(adj.get(a) ?? []), b]); adj.set(b, [...(adj.get(b) ?? []), a]); }
  const used = new Set<string>(), key = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
  const walk = (s: number) => {
    const line = [s];
    for (let cur = s; ;) {
      const nx = (adj.get(cur) ?? []).find((n) => !used.has(key(cur, n)));
      if (nx === undefined) return line;
      used.add(key(cur, nx)); line.push(nx); cur = nx;
    }
  };
  const out: number[][] = [];
  for (const [v, ns] of adj) if (ns.length !== 2) while (ns.some((n) => !used.has(key(v, n)))) out.push(walk(v));
  for (const [a, b] of segs) if (!used.has(key(a, b))) out.push(walk(a));
  return out;
}

/* ------------------------------------------------------------------ round solids */

/** A sampled curve cut into runs of equal visibility (a segment takes the visibility of its first point). */
function runs(pts: readonly Pt2[], vis: readonly boolean[], closed: boolean) {
  const out = { visible: [] as Pt2[][], hidden: [] as Pt2[][] };
  const n = pts.length, segs = closed ? n : n - 1;
  if (segs < 1) return out;
  // a closed curve starts where the visibility changes, so that no run is cut in two
  const start = closed ? Math.max(0, vis.findIndex((v, i) => v !== vis[(i + n - 1) % n])) : 0;
  let cur: Pt2[] = [pts[start]!], state = vis[start]!;
  for (let k = 0; k < segs; k++) {
    const i = (start + k) % n, j = (i + 1) % n;
    if (vis[i] !== state) { (state ? out.visible : out.hidden).push(cur); cur = [pts[i]!]; state = vis[i]!; }
    cur.push(pts[j]!);
  }
  (state ? out.visible : out.hidden).push(cur);
  return out;
}

function renderRound(m: Model3D, R: M3, cam: ReturnType<typeof camera>) {
  const r = dim(m, "radius");
  const sy = m.solid === "ellipsoid" ? dim(m, "height") / 2 : r;
  const S: V3 = [r, sy, r];
  const c0: V3 = m.solid === "hemisphere" ? [0, -r / 2, 0] : [0, 0, 0];
  const at = (x: V3): Pt2 => cam.draw(apply(R, [c0[0] + S[0] * x[0], c0[1] + S[1] * x[1], c0[2] + S[2] * x[2]]));
  // the view in the unit sphere's coordinates: (R S)^-1 v = S^-1 R^T v
  const v = apply(transpose(R), cam.view), w: V3 = [v[0] / Math.max(S[0], 1e-9), v[1] / Math.max(S[1], 1e-9), v[2] / Math.max(S[2], 1e-9)];
  const wl = Math.hypot(...w) || 1, wn: V3 = [w[0] / wl, w[1] / wl, w[2] / wl];
  // two unit vectors across the view: the outline is the great circle between them
  const t0: V3 = Math.abs(wn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u1raw: V3 = [t0[1] * wn[2] - t0[2] * wn[1], t0[2] * wn[0] - t0[0] * wn[2], t0[0] * wn[1] - t0[1] * wn[0]];
  const l1 = Math.hypot(...u1raw), u1: V3 = [u1raw[0] / l1, u1raw[1] / l1, u1raw[2] / l1];
  const u2: V3 = [wn[1] * u1[2] - wn[2] * u1[1], wn[2] * u1[0] - wn[0] * u1[2], wn[0] * u1[1] - wn[1] * u1[0]];
  const K = 96, T = Array.from({ length: K }, (_, i) => (2 * Math.PI * i) / K);
  const rim = T.map((t) => [Math.cos(t), 0, Math.sin(t)] as V3);
  const outline = T.map((t) => [u1[0] * Math.cos(t) + u2[0] * Math.sin(t), u1[1] * Math.cos(t) + u2[1] * Math.sin(t), u1[2] * Math.cos(t) + u2[2] * Math.sin(t)] as V3);
  const out = { visible: [] as Pt2[][], hidden: [] as Pt2[][] };
  const add = (x: { visible: Pt2[][]; hidden: Pt2[][] }) => { out.visible.push(...x.visible); out.hidden.push(...x.hidden); };
  if (m.solid === "hemisphere") {
    // the dome's part of the outline; the rim, seen if the dome or the flat face in front of it faces the viewer
    const dome = runs(outline.map(at), outline.map((x) => x[1] >= -1e-9), true);
    out.visible.push(...dome.visible);
    add(runs(rim.map(at), rim.map((x) => dot(x, w) > 0 || -w[1] > 0), true));
  } else {
    out.visible.push([...outline.map(at), at(outline[0]!)]);
    add(runs(rim.map(at), rim.map((x) => dot(x, w) > 0), true));
  }
  return out;
}

/* ------------------------------------------------------------------ the drawing */

/** A drawn cross-section: its area to fill, and its edges (visible, or hidden: behind the solid's surface). */
export interface SectionDrawing { readonly fill: Pt2[]; readonly visible: Pt2[][]; readonly hidden: Pt2[][] }

/** The clean school drawing of a solid: visible lines, and hidden lines (to draw dashed), as polylines; and
 *  its cross-sections, if any. */
export function renderSolid(m: Model3D): { visible: Pt2[][]; hidden: Pt2[][]; sections: SectionDrawing[] } {
  const R = rotation(m.yaw, m.pitch, m.roll), cam = camera(m);
  const sections = (m.sections ?? []).flatMap((s) => { const d = drawSection(m, s, R, cam); return d ? [d] : []; });
  const mesh = solidMesh(m.solid, m.dims);
  if (!mesh) {
    const r = renderRound(m, R, cam);
    return { visible: r.visible.map((l) => l.map(round)), hidden: r.hidden.map((l) => l.map(round)), sections };
  }
  const pts = mesh.verts.map((v) => round(cam.draw(apply(R, v))));
  const edges = meshEdges(mesh, R, cam.view);
  const lines = (hidden: boolean) => chain(edges.filter((e) => e.hidden === hidden).map((e) => [e.a, e.b] as const)).map((l) => l.map((i) => pts[i]!));
  return { visible: lines(false), hidden: lines(true), sections };
}

/** The drawing as SVG path data: `d` for the visible lines, `hidden` for the dashed ones; per cross-section
 *  `fill` (a closed path to fill), `d` and `hidden` (its edges). */
export function solidSvg(m: Model3D): { d: string; hidden: string; sections: { fill: string; d: string; hidden: string }[] } {
  const path = (ls: readonly (readonly Pt2[])[]) => ls.map((l) => l.map((p, i) => `${i ? "L" : "M"}${p.x} ${p.y}`).join(" ")).join(" ");
  const r = renderSolid(m);
  return {
    d: path(r.visible), hidden: path(r.hidden),
    sections: r.sections.map((x) => ({ fill: path([x.fill]) + " Z", d: path(x.visible), hidden: path(x.hidden) })),
  };
}

/* ------------------------------------------------------------------ cross-sections */

/** Half the size of a solid along its own x, y and z: section points are kept as fractions of it. */
export function extent(solid: SolidKind, dims: Readonly<Record<string, number>>): [number, number, number] {
  const d = (k: string) => Math.max(Math.abs(dims[k] ?? 0), 1e-9);
  switch (solid) {
    case "cube": return [d("edge") / 2, d("edge") / 2, d("edge") / 2];
    case "square_pyramid": return [d("base") / 2, d("height") / 2, d("base") / 2];
    case "triangular_pyramid": return [d("base") / Math.sqrt(3), d("height") / 2, d("base") / Math.sqrt(3)];
    case "cylinder": case "cone": return [d("radius"), d("height") / 2, d("radius")];
    case "frustum": { const r = Math.max(d("radiusTop"), d("radiusBottom")); return [r, d("height") / 2, r]; }
    case "sphere": case "hemisphere": return [d("radius"), d("radius"), d("radius")];
    case "ellipsoid": return [d("radius"), d("height") / 2, d("radius")];
  }
}

/** Every solid as flat faces (the round ones as a fine net), for sections and for picking points. */
function fullMesh(solid: SolidKind, dims: Readonly<Record<string, number>>): Mesh {
  const mesh = solidMesh(solid, dims);
  if (mesh) return mesh;
  const r = Math.abs(dims.radius ?? 0), sy = solid === "ellipsoid" ? Math.abs(dims.height ?? 0) / 2 : r;
  const y0 = solid === "hemisphere" ? -r / 2 : 0, LAT = solid === "hemisphere" ? 12 : 24, top = Math.PI / 2;
  const bottom = solid === "hemisphere" ? 0 : -Math.PI / 2;
  const verts: V3[] = [], faces: { idx: number[]; smooth: boolean }[] = [];
  const at = (i: number, j: number) => i * RING + j;
  for (let i = 0; i <= LAT; i++) {
    const phi = bottom + ((top - bottom) * i) / LAT;
    for (let j = 0; j < RING; j++) {
      const t = (2 * Math.PI * j) / RING;
      verts.push([r * Math.cos(phi) * Math.cos(t), y0 + sy * Math.sin(phi), r * Math.cos(phi) * Math.sin(t)]);
    }
  }
  for (let i = 0; i < LAT; i++) for (let j = 0; j < RING; j++) {
    const k = (j + 1) % RING, idx = [at(i, j), at(i, k), at(i + 1, k), at(i + 1, j)];
    faces.push({ idx: idx.filter((v, n) => idx.findIndex((w) => verts[w]!.every((c, q) => Math.abs(c - verts[v]![q]!) < 1e-9)) === n), smooth: true });
  }
  if (solid === "hemisphere") faces.push({ idx: Array.from({ length: RING }, (_, j) => at(0, j)), smooth: false });
  return { verts, faces: faces.filter((f) => f.idx.length >= 3) };
}

/** Outward face planes of a convex mesh: normal n and offset c (n·x = c on the face). */
function planes(mesh: Mesh): { n: V3; c: number }[] {
  return normals(mesh.verts, mesh.faces).map((n, f) => {
    const l = Math.hypot(...n) || 1, u: V3 = [n[0] / l, n[1] / l, n[2] / l];
    return { n: u, c: dot(u, mesh.verts[mesh.faces[f]!.idx[0]!]!) };
  });
}

/** The section of a solid by a plane: its corners in order (own coordinates), the pieces of its edge per face,
 *  and its area. Null when the three points do not make a plane or the plane misses the solid. */
export function sectionOf(m: Pick<Model3D, "solid" | "dims">, s: Section): { corners: V3[]; pieces: { a: V3; b: V3; face: number }[]; area: number; sides: number } | null {
  const ext = extent(m.solid, m.dims), mesh = fullMesh(m.solid, m.dims);
  const [a, b, c] = s.points.map((p) => [p[0] * ext[0], p[1] * ext[1], p[2] * ext[2]] as V3) as [V3, V3, V3];
  if (!a || !b || !c) return null;
  const u: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v: V3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const nr: V3 = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], nl = Math.hypot(...nr);
  const size = Math.max(...ext);
  if (nl < 1e-6 * size * size) return null;
  const n: V3 = [nr[0] / nl, nr[1] / nl, nr[2] / nl], off = dot(n, a), eps = 1e-7 * size;
  const dist = mesh.verts.map((p) => dot(n, p) - off);
  const pieces: { a: V3; b: V3; face: number }[] = [];
  mesh.faces.forEach(({ idx }, f) => {
    if (idx.every((i) => Math.abs(dist[i]!) <= eps)) return; // a face in the plane: its edges are found anyway
    const hits: V3[] = [];
    idx.forEach((i, k) => {
      const j = idx[(k + 1) % idx.length]!, di = dist[i]!, dj = dist[j]!, P = mesh.verts[i]!, Q = mesh.verts[j]!;
      if (Math.abs(di) <= eps) hits.push(P);
      else if ((di < -eps && dj > eps) || (di > eps && dj < -eps)) { const t = di / (di - dj); hits.push([P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1]), P[2] + t * (Q[2] - P[2])]); }
    });
    const uniq = hits.filter((p, k) => hits.findIndex((q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) <= eps * 10) === k);
    if (uniq.length >= 2) pieces.push({ a: uniq[0]!, b: uniq[uniq.length - 1]!, face: f });
  });
  if (!pieces.length) return null;
  // the corners: all piece ends, in order around their middle (the section of a convex solid is convex)
  const all = pieces.flatMap((p) => [p.a, p.b]);
  const pts = all.filter((p, k) => all.findIndex((q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) <= 1e-6 * size) === k);
  if (pts.length < 3) return null;
  const mid = pts.reduce<[number, number, number]>((acc, p) => [acc[0] + p[0] / pts.length, acc[1] + p[1] / pts.length, acc[2] + p[2] / pts.length], [0, 0, 0]);
  const e1raw: V3 = Math.abs(n[0]) < 0.9 ? [0, n[2], -n[1]] : [-n[2], 0, n[0]], e1l = Math.hypot(...e1raw), e1: V3 = [e1raw[0] / e1l, e1raw[1] / e1l, e1raw[2] / e1l];
  const e2: V3 = [n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]];
  const ang = (p: V3) => { const d: V3 = [p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]]; return Math.atan2(dot(d, e2), dot(d, e1)); };
  const corners = [...pts].sort((p, q) => ang(p) - ang(q));
  let area = 0;
  corners.forEach((p, k) => {
    const q = corners[(k + 1) % corners.length]!;
    const x: V3 = [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    area += dot(x, n) / 2;
  });
  // real corners: where the edge turns (a round section has many tiny turns: sides = 0)
  const turn = corners.filter((p, k) => {
    const o = corners[(k + corners.length - 1) % corners.length]!, q = corners[(k + 1) % corners.length]!;
    const d1: V3 = [p[0] - o[0], p[1] - o[1], p[2] - o[2]], d2: V3 = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
    return Math.acos(Math.max(-1, Math.min(1, dot(d1, d2) / (Math.hypot(...d1) * Math.hypot(...d2) || 1)))) > 2 * RAD;
  });
  const curved = pieces.some((p) => mesh.faces[p.face]!.smooth) && turn.length > 8;
  return { corners, pieces, area: Math.abs(area), sides: curved ? 0 : turn.length };
}

function drawSection(m: Model3D, s: Section, R: M3, cam: ReturnType<typeof camera>): SectionDrawing | null {
  const sec = sectionOf(m, s);
  if (!sec) return null;
  const mesh = fullMesh(m.solid, m.dims), world = mesh.verts.map((v) => apply(R, v));
  const front = normals(world, mesh.faces).map((n) => dot(n, cam.view) > 1e-9 * Math.hypot(...n));
  const at = (p: V3) => round(cam.draw(apply(R, p)));
  // pieces on a face toward the viewer are seen; joined into lines where they meet
  const join = (ps: { a: V3; b: V3 }[]) => {
    const keys = new Map<string, number>(), pts: Pt2[] = [];
    const id = (p: V3) => { const q = at(p), k = `${q.x},${q.y}`; if (!keys.has(k)) { keys.set(k, pts.length); pts.push(q); } return keys.get(k)!; };
    return chain(ps.map((p) => [id(p.a), id(p.b)] as const).filter(([x, y]) => x !== y)).map((l) => l.map((i) => pts[i]!));
  };
  return { fill: sec.corners.map(at), visible: join(sec.pieces.filter((p) => front[p.face])), hidden: join(sec.pieces.filter((p) => !front[p.face])) };
}

/** Where a point of a solid (own coordinates / extent, as in a section) is drawn. */
export function drawPoint(m: Model3D, p: readonly [number, number, number]): Pt2 {
  const ext = extent(m.solid, m.dims);
  return round(camera(m).draw(apply(rotation(m.yaw, m.pitch, m.roll), [p[0] * ext[0], p[1] * ext[1], p[2] * ext[2]])));
}

/** The point of a solid under a point of the drawing, in own coordinates / extent (for a section): a corner, the
 *  middle of an edge, the centre of a round face or the apex when within `snap` of it (hidden ones too, as they
 *  are drawn dashed), else the surface toward the viewer. Null outside the solid. */
export function pickPoint(m: Model3D, at: Pt2, snap = 12): [number, number, number] | null {
  const R = rotation(m.yaw, m.pitch, m.roll), cam = camera(m), ext = extent(m.solid, m.dims);
  const unit = (p: V3): [number, number, number] => [p[0] / ext[0], p[1] / ext[1], p[2] / ext[2]];
  const mesh = solidMesh(m.solid, m.dims);
  const marks: V3[] = [];
  if (mesh && !mesh.faces.some((f) => f.smooth)) {
    marks.push(...mesh.verts);
    for (const { idx } of mesh.faces) idx.forEach((i, k) => { const P = mesh.verts[i]!, Q = mesh.verts[idx[(k + 1) % idx.length]!]!; marks.push([(P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2, (P[2] + Q[2]) / 2]); });
  } else {
    // round solids: the centres of the flat faces and the ends of the axis, and the rims' quarter points
    const [rx, hy] = ext;
    for (const y of m.solid === "hemisphere" ? [-hy / 2, hy / 2] : [-hy, hy]) marks.push([0, y, 0]);
    if (m.solid !== "sphere" && m.solid !== "ellipsoid") for (const y of m.solid === "hemisphere" ? [-hy / 2] : [-hy, hy]) {
      const r = m.solid === "cone" && y > 0 ? 0 : m.solid === "frustum" ? Math.abs(m.dims[y > 0 ? "radiusTop" : "radiusBottom"] ?? 0) : rx;
      if (r > 0) for (let q = 0; q < 4; q++) marks.push([r * Math.cos((q * Math.PI) / 2), y, r * Math.sin((q * Math.PI) / 2)]);
    } else for (let q = 0; q < 4; q++) marks.push([rx * Math.cos((q * Math.PI) / 2), 0, rx * Math.sin((q * Math.PI) / 2)]);
  }
  let best: V3 | null = null, bd = snap;
  for (const p of marks) { const q = cam.draw(apply(R, p)), d = Math.hypot(q.x - at.x, q.y - at.y); if (d < bd) { bd = d; best = p; } }
  if (best) return unit(best);
  // the line of sight through the point: world O + t·view; in own coordinates (R is a rotation: R^T = R^-1)
  const O: V3 = [at.x - m.center.x, -(at.y - m.center.y), 0], Rt = transpose(R);
  const o = apply(Rt, O), dv = apply(Rt, cam.view);
  let t0 = -Infinity, t1 = Infinity;
  for (const { n, c } of planes(fullMesh(m.solid, m.dims))) {
    const nd = dot(n, dv), num = c - dot(n, o);
    if (Math.abs(nd) < 1e-12) { if (num < 0) return null; continue; }
    const t = num / nd;
    if (nd > 0) t1 = Math.min(t1, t); else t0 = Math.max(t0, t);
  }
  if (t0 > t1) return null;
  return unit([o[0] + t1 * dv[0], o[1] + t1 * dv[1], o[2] + t1 * dv[2]]);
}
