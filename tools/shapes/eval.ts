/**
 * Accuracy of the shape recognizer on synthetic drawings (tools/shapes/synth.ts), per shape, with
 * the most frequent confusions. Usage: node tools/shapes/eval.ts [samples per shape] [seed] [--kinds a,b] [--json out.json]
 */
import { writeFileSync } from "node:fs";
import { SHAPES, type Shape2D, type Shape3D, type ShapeKind } from "../../src/shapes/catalog.ts";
import { recognizeShapes } from "../../src/shapes/recognize.ts";
import { mulberry32, synth, type Rng } from "./synth.ts";
import { synth3d } from "./synth3d.ts";

/** A synthetic drawing of any shape, flat or solid. */
export const drawing = (kind: ShapeKind, r: Rng) =>
  SHAPES.find((s) => s.kind === kind)!.dim === 3 ? synth3d(kind as Shape3D, r) : synth(kind as Shape2D, r);

export function evaluate(n: number, seed: number, only?: readonly ShapeKind[]) {
  const kinds = only ?? SHAPES.filter((s) => s.available).map((s) => s.kind);
  const rows = kinds.map((kind, k) => {
    const r = mulberry32(seed * 1000 + k);
    const conf = new Map<string, number>();
    let top1 = 0, top3 = 0, ms = 0;
    for (let i = 0; i < n; i++) {
      const strokes = drawing(kind, r);
      const t0 = performance.now();
      const res = recognizeShapes(strokes);
      ms += performance.now() - t0;
      const got = res.status === "proposal" ? res.candidates[0]!.shape : "(none)";
      if (got === kind) top1++;
      if (res.candidates.slice(0, 3).some((c) => c.shape === kind)) top3++;
      if (got !== kind) conf.set(got, (conf.get(got) ?? 0) + 1);
    }
    const confusions = [...conf.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([s, c]) => `${s} ${c}`);
    return { kind, top1: top1 / n, top3: top3 / n, msPerShape: ms / n, confusions };
  });
  const mean = (f: (x: (typeof rows)[number]) => number) => rows.reduce((s, x) => s + f(x), 0) / rows.length;
  return { n, seed, top1: mean((x) => x.top1), top3: mean((x) => x.top3), msPerShape: mean((x) => x.msPerShape), rows };
}

if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, "/").replace(/^([A-Za-z]):/, "/$1:")}` || process.argv[1]?.endsWith("eval.ts")) {
  const n = Number(process.argv[2] ?? 200), seed = Number(process.argv[3] ?? 1);
  const k = process.argv.indexOf("--kinds");
  const res = evaluate(n, seed, k > 0 ? process.argv[k + 1]!.split(",") as ShapeKind[] : undefined);
  for (const x of res.rows)
    console.log(`${x.kind.padEnd(14)} top1 ${(x.top1 * 100).toFixed(1).padStart(5)}%  top3 ${(x.top3 * 100).toFixed(1).padStart(5)}%  ${x.msPerShape.toFixed(2)} ms  ${x.confusions.join(", ")}`);
  console.log(`${"mean".padEnd(14)} top1 ${(res.top1 * 100).toFixed(1).padStart(5)}%  top3 ${(res.top3 * 100).toFixed(1).padStart(5)}%  ${res.msPerShape.toFixed(2)} ms`);
  const j = process.argv.indexOf("--json");
  if (j > 0) writeFileSync(process.argv[j + 1]!, JSON.stringify(res, null, 2) + "\n");
}
