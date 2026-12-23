import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { CharLm, createTextRecognizer } from "../src/index.ts";

// End-to-end for the line-image models (Arabic, French): strokes -> renderLineImage -> ONNX ->
// CTC (+LM) in onnxruntime-web. ASTERINK_LINES_DIR holds lines.onnx (any variant), itos.json,
// charlm.json.gz and cases.json (training/scripts/make_lines_e2e_cases.py; dataset images traced to
// strokes, so not in git). ASTERINK_LINES_ALPHA / _BETA: the LM weights chosen on dev.
const dir = process.env.ASTERINK_LINES_DIR ?? "";
const have = dir !== "" && existsSync(join(dir, "cases.json"));

function cer(pairs: [string, string][]): number {
  let e = 0, n = 0;
  for (const [r, h] of pairs) {
    const a = [...r], b = [...h];
    let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      const cur = [i];
      for (let j = 1; j <= b.length; j++) cur[j] = Math.min(prev[j]! + 1, cur[j - 1]! + 1, prev[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = cur;
    }
    e += prev[b.length]!; n += a.length;
  }
  return e / Math.max(n, 1);
}

test("line-image model reads strokes drawn by renderLineImage", { skip: !have && "ASTERINK_LINES_DIR not set" }, async () => {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(join(dir, "lines.onnx"));
  const tensor = (type: "float32" | "int64" | "bool", data: Float32Array | BigInt64Array | Uint8Array, dims: readonly number[]) =>
    new ort.Tensor(type, data, [...dims]);
  const itos = JSON.parse(readFileSync(join(dir, "itos.json"), "utf-8")) as string[];
  const lm = new CharLm(JSON.parse(gunzipSync(readFileSync(join(dir, "charlm.json.gz"))).toString("utf-8")));
  const { python_greedy, python_traced, rtl, cases } = JSON.parse(readFileSync(join(dir, "cases.json"), "utf-8")) as
    { python_greedy: { cer: number }; python_traced: { cer: number }; rtl: boolean; cases: { label: string; strokes: number[][][] }[] };
  const alpha = Number(process.env.ASTERINK_LINES_ALPHA ?? 0.3), beta = Number(process.env.ASTERINK_LINES_BETA ?? 2.0);
  const greedy = createTextRecognizer({ kind: "lines", session, tensor, itos, rtl });
  const withLm = createTextRecognizer({ kind: "lines", session, tensor, itos, rtl, lm, alpha, beta, beam: 16 });
  const g: [string, string][] = [], l: [string, string][] = [];
  let msL = 0;
  for (const c of cases) {
    const strokes = c.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) }));
    g.push([c.label, (await greedy.recognize(strokes)).text]);
    const r = await withLm.recognize(strokes); l.push([c.label, r.text]); msL += r.ms;
  }
  const cg = cer(g), cl = cer(l);
  console.log(JSON.stringify({ n: cases.length, python_greedy_on_images: python_greedy.cer,
    python_traced_training_preprocessing: python_traced.cer, ts_redrawn_greedy: +cg.toFixed(4),
    ts_redrawn_lm: +cl.toFixed(4), ms_lm: +(msL / cases.length).toFixed(1) }));
  // Tracing a 64 px test image loses detail by itself, so the reference is Python on the same traced
  // strokes, drawn and prepared like the training images.
  assert.ok(cg < python_traced.cer + 0.03, "the TypeScript drawing reads about as well as the training preprocessing");
  assert.ok(cl <= cg, "the LM does not hurt");
});
