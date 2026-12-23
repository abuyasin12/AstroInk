import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { join } from "node:path";
import { CharLm, createTextRecognizer } from "../src/index.ts";

// End-to-end: an exported text ink model reads dataset words from their strokes in onnxruntime-web
// (WASM, 1 thread). ASTERINK_TEXT_DIR holds encoder.onnx, vocab.json, charlm.json(.gz) and
// cases.json (training/scripts/make_text_e2e_cases.py; dataset ink, so not in git). Skipped otherwise.
const dir = process.env.ASTERINK_TEXT_DIR ?? "";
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

test("text ink model in the browser runtime: same accuracy as Python, LM helps", { skip: !have && "ASTERINK_TEXT_DIR not set" }, async () => {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(join(dir, "encoder.onnx"));
  const tensor = (type: "float32" | "int64" | "bool", data: Float32Array | BigInt64Array | Uint8Array, dims: readonly number[]) =>
    new ort.Tensor(type, data, [...dims]);
  const itos = JSON.parse(readFileSync(join(dir, "vocab.json"), "utf-8")) as string[];
  const lmPath = join(dir, "charlm.json.gz");
  const lm = new CharLm(JSON.parse(gunzipSync(readFileSync(lmPath)).toString("utf-8")));
  const { python_greedy, cases } = JSON.parse(readFileSync(join(dir, "cases.json"), "utf-8")) as
    { python_greedy: { cer: number }; cases: { label: string; strokes: number[][][] }[] };
  const alpha = Number(process.env.ASTERINK_TEXT_ALPHA ?? 0.4), beta = Number(process.env.ASTERINK_TEXT_BETA ?? 1.0);
  const greedy = createTextRecognizer({ kind: "ink", session, tensor, itos });
  const withLm = createTextRecognizer({ kind: "ink", session, tensor, itos, lm, alpha, beta, beam: 16 });
  const g: [string, string][] = [], l: [string, string][] = [];
  let msG = 0, msL = 0;
  for (const c of cases) {
    const strokes = c.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) }));
    const a = await greedy.recognize(strokes); g.push([c.label, a.text]); msG += a.ms;
    const b = await withLm.recognize(strokes); l.push([c.label, b.text]); msL += b.ms;
  }
  const cg = cer(g), cl = cer(l);
  console.log(JSON.stringify({ n: cases.length, python_greedy_cer: python_greedy.cer, ts_greedy_cer: +cg.toFixed(4),
    ts_lm_cer: +cl.toFixed(4), ms_greedy: +(msG / cases.length).toFixed(1), ms_lm: +(msL / cases.length).toFixed(1) }));
  assert.ok(cg <= python_greedy.cer + 0.02, "greedy CER close to Python (features recomputed from the strokes)");
  assert.ok(cl < cg, "the LM lowers the CER");
});
