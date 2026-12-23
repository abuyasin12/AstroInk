/**
 * Measure the shape recognizer on real drawings from Quick, Draw! (Google, CC BY 4.0), used only as a test set.
 * The drawings are not in the repo: download the "raw" ndjson per category first (the original points and times;
 * the "simplified" set has curves cut into straight pieces, unlike whiteboard ink), e.g.
 *   curl -s https://storage.googleapis.com/quickdraw_dataset/full/raw/circle.ndjson | head -n 2000 > qd/circle.ndjson
 * Usage: node tools/shapes/quickdraw.ts <dir> [max per category] [--from k] [--json out]
 * Tuning used drawings 0-499 of each category; report on --from 1000 (not looked at).
 * Only drawings the Quick, Draw! game itself recognised (`recognized: true`) are used.
 * Quick, Draw! drawings are made with a mouse or finger in under 20 seconds: rougher than on a whiteboard.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { inkCloses, recognizeShapes } from "../../src/shapes/recognize.ts";
import type { Stroke } from "../../src/packages.ts";

/** Quick, Draw! category -> what we expect: strict = the exact shape, ok = also acceptable. */
export const CATEGORIES: Record<string, { strict: string[]; ok: string[]; closed?: boolean }> = {
  circle: { closed: true, strict: ["circle"], ok: ["circle", "ellipse"] },
  square: { closed: true, strict: ["square"], ok: ["square", "rectangle"] },
  triangle: { closed: true, strict: ["triangle"], ok: ["triangle"] },
  hexagon: { closed: true, strict: ["hexagon"], ok: ["hexagon"] },
  octagon: { closed: true, strict: ["octagon"], ok: ["octagon"] },
  star: { closed: true, strict: ["star"], ok: ["star"] },
  cloud: { closed: true, strict: ["cloud"], ok: ["cloud"] },
  line: { strict: ["line"], ok: ["line"] },
  diamond: { strict: ["rhombus"], ok: ["rhombus", "square"] },
  // No shape of ours: the right answer is "none".
  zigzag: { strict: ["(none)"], ok: ["(none)"] },
  squiggle: { strict: ["(none)"], ok: ["(none)"] },
};

type Drawing = { word: string; recognized: boolean; drawing: number[][][] };

export function strokesOf(d: Drawing): Stroke[] {
  let t = 0;
  return d.drawing.map(([xs, ys, ts], i) => ({
    id: `s${i}`,
    points: xs!.map((x, k) => ({ x, y: ys![k]!, t: ts?.[k] ?? (t += 10) })),
  }));
}

export function measure(dir: string, max = 1000, from = 0) {
  const rows = [];
  for (const [cat, want] of Object.entries(CATEGORIES)) {
    const file = join(dir, `${cat}.ndjson`);
    if (!existsSync(file)) continue;
    const ds = readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l) as Drawing)
      .filter((d) => d.recognized).slice(from, from + max);
    let strict = 0, ok = 0, top3 = 0, ms = 0, done = 0, doneOk = 0;
    const got: Record<string, number> = {};
    for (const d of ds) {
      const strokes = strokesOf(d);
      const t0 = performance.now();
      const r = recognizeShapes(strokes);
      ms += performance.now() - t0;
      const best = r.status === "proposal" ? r.candidates[0]!.shape : "(none)";
      // Quick, Draw! ends a drawing as soon as the game guesses it: many outlines are unfinished
      if (want.closed && inkCloses(strokes)) { done++; if (want.ok.includes(best)) doneOk++; }
      got[best] = (got[best] ?? 0) + 1;
      if (want.strict.includes(best)) strict++;
      if (want.ok.includes(best)) ok++;
      const three = r.status === "proposal" ? r.candidates.slice(0, 3).map((c) => c.shape) : ["(none)"];
      if (three.some((s) => want.ok.includes(s))) top3++;
    }
    const n = ds.length;
    const confusions = Object.entries(got).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${(100 * v / n).toFixed(1)}%`);
    const finished = want.closed ? { finished: done / n, okFinished: doneOk / Math.max(done, 1) } : {};
    rows.push({ category: cat, n, strict: strict / n, ok: ok / n, top3: top3 / n, ...finished, msPerShape: ms / n, got: confusions });
  }
  return rows;
}

if (import.meta.url === `file:///${process.argv[1]!.replace(/\\/g, "/").replace(/^\//, "")}` || process.argv[1]?.endsWith("quickdraw.ts")) {
  const dir = process.argv[2];
  if (!dir) { console.error("usage: node tools/shapes/quickdraw.ts <dir> [max] [--json out]"); process.exit(2); }
  const max = Number(process.argv[3] ?? 1000);
  const f = process.argv.indexOf("--from");
  const from = f > 0 ? Number(process.argv[f + 1]) : 0;
  const rows = measure(dir, Number.isFinite(max) ? max : 1000, from);
  for (const r of rows)
    console.log(`${r.category.padEnd(9)} n=${r.n} strict ${(100 * r.strict).toFixed(1)}%  ok ${(100 * r.ok).toFixed(1)}%  top3 ${(100 * r.top3).toFixed(1)}%${"finished" in r ? `  finished ${(100 * r.finished!).toFixed(0)}%: ok ${(100 * r.okFinished!).toFixed(1)}%` : ""}  ${r.msPerShape.toFixed(2)} ms | ${r.got.slice(0, 5).join(", ")}`);
  const j = process.argv.indexOf("--json");
  if (j > 0) writeFileSync(process.argv[j + 1]!, JSON.stringify({ source: "Quick, Draw! raw (CC BY 4.0), recognized only", from, rows }, null, 2) + "\n");
}
