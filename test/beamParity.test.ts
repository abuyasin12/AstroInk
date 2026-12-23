import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { createOnnxModel } from "../src/model/onnxModel.ts";

// Ensemble beam search + LM rescoring in TypeScript against the Python reference
// (training/scripts/make_beam_parity.py). ASTERINK_BEAM_PARITY points at parity_beam.json; the
// ONNX graphs are taken from <checkpoint dir>/onnx and <lm dir>/onnx. Skipped when not set.
const file = process.env.ASTERINK_BEAM_PARITY ?? "";
const have = file !== "" && existsSync(file);

test("ensemble beam search with LM rescoring reproduces Python", { skip: !have && "ASTERINK_BEAM_PARITY not set" }, async () => {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const spec = JSON.parse(readFileSync(file, "utf-8")) as
    { models: string; lm: string; lm_weight: number; len_bonus: number; beam: number; cases: { id: string; tokens: number[] }[] };
  const sub = process.env.ASTERINK_ONNX_SUBDIR ?? "onnx";  // e.g. onnx-int8
  const dirs = spec.models.split(",").map((p) => join(dirname(p), sub));
  const sessions = await Promise.all(dirs.map(async (d) => ({
    encoder: await ort.InferenceSession.create(join(d, "encoder.onnx")),
    decoder: await ort.InferenceSession.create(join(d, "decoder.onnx")),
  })));
  const lm = spec.lm ? await ort.InferenceSession.create(join(dirname(spec.lm), "onnx", "lm.onnx")) : undefined;
  const vocab = JSON.parse(readFileSync(join(dirs[0]!, "vocab.json"), "utf-8")) as string[];
  const inks = JSON.parse(readFileSync(join(dirs[0]!, "parity.json"), "utf-8")) as { id: string; strokes: number[][][] }[];
  const tensor = (type: "float32" | "int64" | "bool", data: Float32Array | BigInt64Array | Uint8Array, dims: readonly number[]) =>
    new ort.Tensor(type, data, [...dims]);
  let got: readonly number[] = [];
  const model = createOnnxModel({
    encoder: sessions[0]!.encoder, decoder: sessions[0]!.decoder, members: sessions.slice(1), tensor, vocab,
    mode: "beam", beam: spec.beam, ...(lm ? { lm } : {}), lmWeight: spec.lm_weight, lenBonus: spec.len_bonus,
    onTokens: (t) => { got = t; },
  });
  let same = 0, ms = 0;
  for (const c of spec.cases) {
    const ink = inks.find((x) => x.id === c.id)!;
    const strokes = ink.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) }));
    const t0 = performance.now();
    await model.recognize({ strokes, corrections: [] }, { signal: new AbortController().signal });
    ms += performance.now() - t0;
    if (JSON.stringify(got) === JSON.stringify(c.tokens)) same++;
    else console.log(`beam differs ${c.id}: ts=${got.map((k) => vocab[k]).join("")} py=${c.tokens.map((k) => vocab[k]).join("")}`);
  }
  console.log(`beam parity ${same}/${spec.cases.length}, ${(ms / spec.cases.length).toFixed(0)} ms per formula ` +
              `(${dirs.length} models, beam ${spec.beam}, LM ${spec.lm ? "yes" : "no"}; WASM, 1 thread)`);
  assert.ok(same >= spec.cases.length - 1, "at most one tie-break difference");
});
