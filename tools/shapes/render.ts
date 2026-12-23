/**
 * A contact sheet as PNG: synthetic drawings (grey) with the recognised clean shape (blue) and its
 * name, for looking at what the recognizer does. No dependencies: a tiny rasteriser and PNG writer.
 * Usage: node tools/shapes/render.ts out.png [kind|all|file.ndjson] [count per kind] [seed] [--wrong]
 * With a Quick, Draw! ndjson file (see quickdraw.ts) it draws those drawings instead of synthetic ones.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { deflateSync } from "node:zlib";
import { SHAPES, type ShapeKind } from "../../src/shapes/catalog.ts";
import { recognizeShapes, type Geometry } from "../../src/shapes/recognize.ts";
import { mulberry32 } from "./synth.ts";
import { drawing } from "./eval.ts";

type P = { x: number; y: number };
const CELL = 200;

class Img {
  readonly px: Uint8Array;
  readonly w: number;
  readonly h: number;
  constructor(w: number, h: number) { this.w = w; this.h = h; this.px = new Uint8Array(w * h * 3).fill(255); }
  dot(x: number, y: number, c: readonly number[], r = 1) {
    for (let dy = -r + 1; dy < r; dy++) for (let dx = -r + 1; dx < r; dx++) {
      const X = Math.round(x + dx), Y = Math.round(y + dy);
      if (X < 0 || Y < 0 || X >= this.w || Y >= this.h) continue;
      const i = (Y * this.w + X) * 3;
      this.px[i] = c[0]!; this.px[i + 1] = c[1]!; this.px[i + 2] = c[2]!;
    }
  }
  line(a: P, b: P, c: readonly number[], r = 1) {
    const n = Math.max(1, Math.ceil(Math.hypot(b.x - a.x, b.y - a.y)));
    for (let k = 0; k <= n; k++) this.dot(a.x + ((b.x - a.x) * k) / n, a.y + ((b.y - a.y) * k) / n, c, r);
  }
  png(): Buffer {
    const raw = Buffer.alloc((this.w * 3 + 1) * this.h);
    for (let y = 0; y < this.h; y++) {
      raw[y * (this.w * 3 + 1)] = 0;
      Buffer.from(this.px.buffer, y * this.w * 3, this.w * 3).copy(raw, y * (this.w * 3 + 1) + 1);
    }
    const crcT = Array.from({ length: 256 }, (_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
    const crc = (b: Buffer) => { let c = 0xffffffff; for (const v of b) c = crcT[(c ^ v) & 0xff]! ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
    const chunk = (t: string, d: Buffer) => {
      const l = Buffer.alloc(4); l.writeUInt32BE(d.length);
      const td = Buffer.concat([Buffer.from(t), d]);
      const c = Buffer.alloc(4); c.writeUInt32BE(crc(td));
      return Buffer.concat([l, td, c]);
    };
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(this.w, 0); ihdr.writeUInt32BE(this.h, 4); ihdr[8] = 8; ihdr[9] = 2;
    return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
  }
}

/** Outline points of a geometry (ellipse sampled; arrow as shaft + head). */
function outline(g: Geometry): P[][] {
  switch (g.type) {
    case "polyline": return [g.points as P[]];
    case "polygon": case "star": case "heart": case "cloud": case "speech_bubble": return [[...g.points, g.points[0]!] as P[]];
    case "solid": return [...g.visible, ...g.hidden.map((l) => l.filter((_, i) => i % 2 === 0 || i === l.length - 1))] as P[][];
    case "ellipse": {
      const r = (g.rotation * Math.PI) / 180;
      return [Array.from({ length: 65 }, (_, i) => {
        const a = (2 * Math.PI * i) / 64, x = g.rx * Math.cos(a), y = g.ry * Math.sin(a);
        return { x: g.cx + x * Math.cos(r) - y * Math.sin(r), y: g.cy + x * Math.sin(r) + y * Math.cos(r) };
      })];
    }
    case "arrow": {
      const ps = g.points as P[];
      const head = (tip: P, from: P): P[] => {
        const a = Math.atan2(from.y - tip.y, from.x - tip.x), w = (28 * Math.PI) / 180;
        return [{ x: tip.x + g.headLength * Math.cos(a + w), y: tip.y + g.headLength * Math.sin(a + w) }, tip,
          { x: tip.x + g.headLength * Math.cos(a - w), y: tip.y + g.headLength * Math.sin(a - w) }];
      };
      const out = [ps, head(ps[ps.length - 1]!, ps[ps.length - 2]!)];
      if (g.heads === "both") out.push(head(ps[0]!, ps[1]!));
      return out;
    }
  }
}

// Green bar: recognised as drawn; red: not. The names per row are printed to the console.
const out = process.argv[2] ?? "shapes.png";
const which = process.argv[3] ?? "all";
const per = Number(process.argv[4] ?? 6), seed = Number(process.argv[5] ?? 3);
const onlyWrong = process.argv.includes("--wrong");
// A Quick, Draw! ndjson file instead of synthetic kinds: one row, "kind" = the file's category.
const qd = which.endsWith(".ndjson") ? readFileSync(which, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as { word: string; recognized: boolean; drawing: number[][][] }).filter((d) => d.recognized) : null;
const qdWant: Record<string, string> = { circle: "circle", square: "square", diamond: "rhombus", zigzag: "(none)", squiggle: "(none)" };
const kinds = (qd ? [qdWant[qd[0]!.word] ?? qd[0]!.word] : which === "all" ? SHAPES.filter((s) => s.available).map((s) => s.kind) : which.split(",")) as ShapeKind[];
let qdAt = 0;
const img = new Img(CELL * per, CELL * kinds.length);
kinds.forEach((kind, row) => {
  const r = mulberry32(seed * 1000 + row);
  const names: string[] = [];
  for (let col = 0, tries = 0; col < per && tries < 500; tries++) {
    if (qd && qdAt >= qd.length) break;
    const strokes = qd ? qd[qdAt++]!.drawing.map(([xs, ys], i) => ({ id: `s${i}`, points: xs!.map((x, k) => ({ x, y: ys![k]!, t: k * 10 })) })) : drawing(kind, r);
    const res = recognizeShapes(strokes);
    if (onlyWrong && res.status === "proposal" && res.candidates[0]!.shape === kind) continue;
    const pts = strokes.flatMap((s) => s.points);
    const x0 = Math.min(...pts.map((p) => p.x)), x1 = Math.max(...pts.map((p) => p.x));
    const y0 = Math.min(...pts.map((p) => p.y)), y1 = Math.max(...pts.map((p) => p.y));
    const s = (CELL - 40) / Math.max(x1 - x0, y1 - y0, 1);
    const T = (p: P) => ({ x: col * CELL + 20 + (p.x - x0) * s, y: row * CELL + 20 + (p.y - y0) * s });
    const best = res.status === "proposal" ? res.candidates[0]! : null;
    const ok = best?.shape === kind;
    for (let i = 0; i < CELL; i++) { img.dot(col * CELL + i, row * CELL, [220, 220, 220]); img.dot(col * CELL, row * CELL + i, [220, 220, 220]); }
    img.line({ x: col * CELL + 4, y: row * CELL + 6 }, { x: col * CELL + 40, y: row * CELL + 6 }, ok ? [40, 160, 60] : [210, 40, 40], 3);
    for (const st of strokes) for (let i = 1; i < st.points.length; i++) img.line(T(st.points[i - 1]!), T(st.points[i]!), [150, 150, 150], 2);
    if (best) for (const pl of outline(best.geometry)) for (let i = 1; i < pl.length; i++) img.line(T(pl[i - 1]!), T(pl[i]!), [30, 90, 220], 1);
    names.push(best ? best.shape : "(none)");
    col++;
  }
  console.log(`row ${row} ${kind}: ${names.join(", ")}`);
});
writeFileSync(out, img.png());
