import { test } from "node:test";
import assert from "node:assert/strict";
import { createRecognizer, n, validateInk, type ModelInput, type RecognitionModel } from "../src/index.ts";

const stroke = (id: string, ...xy: number[]) => ({
  id,
  points: Array.from({ length: xy.length / 2 }, (_, i) => ({ x: xy[2 * i]!, y: xy[2 * i + 1]! })),
});

/** A fake model for contract tests; real models live in separate packages. */
function fakeModel(behaviour: (input: ModelInput, signal: AbortSignal) => Promise<any>): RecognitionModel {
  return {
    id: "fake",
    version: "0",
    scoreKind: "none",
    calibrated: false,
    recognize: (input, { signal }) => behaviour(input, signal),
  };
}

const ok = fakeModel(async (input) => ({
  notation: n.row(n.id("x", [input.strokes[0]!.id]), n.op("plus"), n.num("1")),
}));

test("proposal requires confirmation and carries outputs", async () => {
  const r = await createRecognizer({ model: ok }).recognize({ requestId: "r1", strokes: [stroke("a", 0, 0, 1, 1)] });
  assert.equal(r.status, "proposal");
  assert.equal(r.requiresConfirmation, true);
  assert.equal(r.latex, "x+1");
  assert.equal(r.diagnostics?.calibrated, false);
});

test("every other reading comes with its own LaTeX and MathML (to show a chosen reading as mathematics)", async () => {
  const model = fakeModel(async () => ({
    notation: n.row(n.id("X"), n.op("plus"), n.num("1")),
    alternatives: [{ notation: n.row(n.id("x"), n.op("plus"), n.num("1")), score: null, p: 0.2 }],
  }));
  const r = await createRecognizer({ model }).recognize({ requestId: "alt", strokes: [stroke("a", 0, 0, 1, 1)] });
  assert.equal(r.alternatives[0]!.latex, "x+1");
  assert.match(r.alternatives[0]!.mathml ?? "", /^<math[^>]*>.*<mi>x<\/mi>.*<\/math>$/s);
  assert.notEqual(r.alternatives[0]!.mathml, r.mathml);
});

test("incomplete notation never requires confirmation", async () => {
  const model = fakeModel(async () => ({ notation: n.row(n.id("x"), n.op("plus"), n.unknown()) }));
  const r = await createRecognizer({ model }).recognize({ requestId: "r2", strokes: [stroke("a", 0, 0)] });
  assert.equal(r.status, "incomplete");
  assert.equal(r.requiresConfirmation, false);
});

test("empty ink, invalid input and unknown correction strokes", async () => {
  const rec = createRecognizer({ model: ok });
  assert.equal((await rec.recognize({ requestId: "e", strokes: [] })).status, "empty");
  assert.equal((await rec.recognize({ requestId: "i", strokes: [{ id: "a", points: [{ x: NaN, y: 0 }] }] })).status, "invalid_input");
  const bad = await rec.recognize({
    requestId: "c",
    strokes: [stroke("a", 0, 0)],
    corrections: [{ type: "symbol", strokeIds: ["nope"], symbol: "1" }],
  });
  assert.equal(bad.status, "invalid_input");
});

test("cancellation is reported as cancelled", async () => {
  const slow = fakeModel(
    (_input, signal) =>
      new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("aborted")))),
  );
  const controller = new AbortController();
  const pending = createRecognizer({ model: slow }).recognize(
    { requestId: "x", strokes: [stroke("a", 0, 0)] },
    { signal: controller.signal },
  );
  controller.abort();
  assert.equal((await pending).status, "cancelled");
});

test("model errors become internal_error, unsupported is explicit", async () => {
  const broken = fakeModel(async () => {
    throw new Error("boom");
  });
  const r = await createRecognizer({ model: broken }).recognize({ requestId: "b", strokes: [stroke("a", 0, 0)] });
  assert.equal(r.status, "internal_error");
  const sum = fakeModel(async () => ({ notation: n.unknown(), unsupported: "summation" }));
  assert.equal((await createRecognizer({ model: sum }).recognize({ requestId: "s", strokes: [stroke("a", 0, 0)] })).status, "unsupported");
});

test("validateInk copies, freezes and rejects bad input", () => {
  const input = [stroke("a", 1, 2)];
  const out = validateInk(input);
  input[0]!.points[0] = { x: 99, y: 99 };
  assert.equal(out[0]!.points[0]!.x, 1);
  assert.ok(Object.isFrozen(out[0]!.points));
  assert.throws(() => validateInk([stroke("a"), stroke("a")]), /Duplicate/);
  // eslint-disable-next-line no-sparse-arrays
  assert.throws(() => validateInk([{ id: "s", points: [, { x: 1, y: 1 }] }]), /finite/);
  assert.throws(() => validateInk(Array.from({ length: 300 }, (_, i) => stroke(`s${i}`))), /More than/);
});
