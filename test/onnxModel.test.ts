import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { computeFeatures, N_FEATURES } from "../src/model/features.ts";
import { ctcAlign, greedyAttention, jointBeamSearch, rescoreSearch, type CtcMatrix } from "../src/model/decode.ts";
import { createOnnxModel } from "../src/model/onnxModel.ts";
import { createRecognizer, toLatex, walk } from "../src/index.ts";

// Needs an exported model with a parity file (training/scripts/export_onnx.py and
// make_onnx_parity.py). Point ASTERINK_ONNX_DIR at RUN/onnx; otherwise the test is skipped.
// The parity file holds dataset inks, so it lives in runs/ (not in git).
const dir = process.env.ASTERINK_ONNX_DIR ?? "";
const have = dir !== "" && existsSync(join(dir, "parity.json"));

interface Case { id: string; strokes: number[][][]; tokens: number[]; tokens_rescore: number[]; tokens_greedy?: number[]; frames: number[]; latex: string }

test("ONNX + TypeScript decoding reproduces the Python decoding (both modes)", { skip: !have && "ASTERINK_ONNX_DIR not set" }, async () => {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const enc = await ort.InferenceSession.create(join(dir, "encoder.onnx"));
  const dec = await ort.InferenceSession.create(join(dir, "decoder.onnx"));
  const vocab = JSON.parse(readFileSync(join(dir, "vocab.json"), "utf-8")) as string[];
  const cases = JSON.parse(readFileSync(join(dir, "parity.json"), "utf-8")) as Case[];
  const tensor = (type: "float32" | "int64" | "bool", data: Float32Array | BigInt64Array | Uint8Array, dims: readonly number[]) =>
    new ort.Tensor(type, data, [...dims]);
  const ids = { blank: vocab.indexOf("<blank>"), pad: vocab.indexOf("<pad>"), bos: vocab.indexOf("<bos>"), eos: vocab.indexOf("<eos>") };
  const i64 = (xs: ArrayLike<number>) => BigInt64Array.from(Array.from(xs), (x) => BigInt(x));
  const V = vocab.length;

  const time = { joint: 0, rescore: 0, greedy: 0, encoder: 0 };
  const same = { joint: 0, rescore: 0, greedy: 0 };
  for (const c of cases) {
    const strokes = c.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) }));
    const t0 = performance.now();
    const f = computeFeatures(strokes);
    const out = await enc.run({
      feats: tensor("float32", f.data, [1, f.length, N_FEATURES]),
      lengths: tensor("int64", i64([f.length]), [1]),
      stroke: tensor("int64", i64(f.strokeOfPoint), [1, f.length]),
    });
    time.encoder += performance.now() - t0;
    const T = Number((out.enc_lengths!.data as BigInt64Array)[0]);
    const ctc: CtcMatrix = { data: (out.ctc_logprobs!.data as Float32Array).subarray(0, T * V), T, V };
    const mem = out.memory!, Tp = mem.dims[1]!, d = mem.dims[2]!;
    const full = async (inputs: readonly (readonly number[])[]) => {
      const B = inputs.length, L = inputs[0]!.length;
      const m = new Float32Array(B * Tp * d);
      for (let b = 0; b < B; b++) m.set((mem.data as Float32Array).subarray(0, Tp * d), b * Tp * d);
      const r = await dec.run({ tokens: tensor("int64", i64(inputs.flat()), [B, L]), memory: tensor("float32", m, [B, Tp, d]),
                                memory_pad: tensor("bool", new Uint8Array(B * Tp), [B, Tp]) });
      return r.logprobs!.data as Float32Array;
    };
    const last = async (prefixes: readonly (readonly number[])[]) => {
      const all = await full(prefixes), B = prefixes.length, L = prefixes[0]!.length;
      const rows = new Float32Array(B * V);
      for (let b = 0; b < B; b++) rows.set(all.subarray((b * L + L - 1) * V, (b * L + L) * V), b * V);
      return rows;
    };
    let t1 = performance.now();
    const joint = await jointBeamSearch(ctc, last, ids, { beam: 8, ctcWeight: 0.3 });
    time.joint += performance.now() - t1;
    t1 = performance.now();
    const rescore = await rescoreSearch(ctc, full, ids, { beam: 8, ctcWeight: 0.3 });
    time.rescore += performance.now() - t1;
    if (JSON.stringify(joint.tokens) === JSON.stringify(c.tokens)) {
      same.joint++;
      assert.deepEqual(ctcAlign(ctc, joint.tokens, ids.blank), c.frames, c.id);
    } else console.log(`joint differs ${c.id}: ts=${joint.tokens.map((k) => vocab[k]).join("")} py=${c.latex}`);
    t1 = performance.now();
    const greedy = await greedyAttention(last, ids, Math.min(200, T + 2));
    time.greedy += performance.now() - t1;
    if (!c.tokens_greedy || JSON.stringify(greedy.tokens) === JSON.stringify(c.tokens_greedy)) same.greedy++;
    else console.log(`greedy differs ${c.id}`);
    if (JSON.stringify(rescore.tokens) === JSON.stringify(c.tokens_rescore)) same.rescore++;
    else console.log(`rescore differs ${c.id}`);
  }
  const per = (x: number) => (x / cases.length).toFixed(1);
  console.log(`token-identical joint ${same.joint}/${cases.length}, rescore ${same.rescore}/${cases.length}, ` +
              `greedy ${same.greedy}/${cases.length}; ` +
              `ms per formula (WASM, 1 thread): features+encoder ${per(time.encoder)}, ` +
              `joint decoding ${per(time.joint)}, rescore decoding ${per(time.rescore)}, greedy decoding ${per(time.greedy)}`);
  assert.ok(same.joint >= cases.length - 1 && same.rescore >= cases.length - 1 && same.greedy >= cases.length - 1,
            "at most one tie-break difference");

  // The full RecognitionModel path through createRecognizer.
  const model = createOnnxModel({ encoder: enc, decoder: dec, tensor, vocab });
  const result = await createRecognizer({ model }).recognize({
    requestId: "parity",
    strokes: cases[0]!.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) })),
  });
  assert.ok(["proposal", "incomplete"].includes(result.status));
  assert.equal(typeof toLatex(result.notation!), "string");

  // Corrections: the first stroke is declared to be "\alpha"; the result must contain an
  // alpha whose source is exactly that stroke. Relation corrections are reported as unsupported.
  const strokes = cases[1]!.strokes.map((s, i) => ({ id: `s${i}`, points: s.map(([x, y, t]) => ({ x: x!, y: y!, t: t! })) }));
  const corrected = await createRecognizer({ model }).recognize({
    requestId: "corr", strokes, corrections: [{ type: "symbol", strokeIds: ["s0"], symbol: "\\alpha" }],
  });
  const nodes = [...walk(corrected.notation!)];
  assert.ok(nodes.some((x) => x.kind === "identifier" && x.name === "alpha" && JSON.stringify(x.source) === '["s0"]'),
            `alpha from s0 expected in ${corrected.latex}`);
  const rel = await createRecognizer({ model }).recognize({
    requestId: "rel", strokes, corrections: [{ type: "relation", from: ["s1"], to: ["s0"], relation: "superscript" }],
  });
  assert.equal(rel.status, "unsupported");
});
