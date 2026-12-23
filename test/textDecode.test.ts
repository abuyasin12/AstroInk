import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { CharLm, type CharLmData } from "../src/text/charLm.ts";
import { ctcBeamLm, ctcGreedy, visualOrder } from "../src/text/ctcLm.ts";
import { renderLineImage } from "../src/text/lineImage.ts";

// Fixture: training/scripts/make_text_fixture.py (Python reference: training/asterink_ml/charlm.py).
const fx = JSON.parse(readFileSync(new URL("./fixtures/text_lm.json", import.meta.url), "utf-8")) as {
  lm: CharLmData; itos: string[]; probs: [string, string, number][];
  cases: { T: number; V: number; logp: number[]; alpha: number; beta: number; beam: number; expected: string }[];
};

test("character LM gives the Python probabilities", () => {
  const lm = new CharLm(fx.lm);
  for (const [ctx, c, p] of fx.probs) assert.ok(Math.abs(lm.prob(ctx, c) - p) < 1e-9, `${JSON.stringify(ctx)} ${c}`);
});

test("CTC beam search with and without LM reproduces Python", () => {
  const lm = new CharLm(fx.lm);
  for (const c of fx.cases) {
    const got = ctcBeamLm(Float32Array.from(c.logp), c.T, c.V, fx.itos, { lm, alpha: c.alpha, beta: c.beta, beam: c.beam });
    assert.equal(got, c.expected);
  }
});

test("greedy CTC collapses repeats and drops blanks", () => {
  const itos = ["<blank>", "a", "b"];
  const lp = Float32Array.from([0, -9, -9, -9, 0, -9, -9, 0, -9, 0, -9, -9, -9, 0, -9, -9, -9, 0]);
  assert.equal(ctcGreedy(lp, 6, 3, itos), "aab");
});

test("Arabic-script output puts digit and Latin runs back in reading order", () => {
  assert.equal(visualOrder("عام 5202 ABC"), "عام 2025 CBA");
});

test("line image: 64 px high, ink in the middle, mirrored for right-to-left", () => {
  const strokes = [{ id: "s0", points: [{ x: 0, y: 0, t: 0 }, { x: 100, y: 0, t: 10 }, { x: 100, y: 20, t: 20 }] }];
  const ltr = renderLineImage(strokes);
  const rtl = renderLineImage(strokes, { rtl: true });
  assert.equal(ltr.height, 64);
  assert.equal(ltr.width, rtl.width);
  const ink = (img: typeof ltr, x: number) => Array.from({ length: 64 }, (_, y) => img.data[y * img.width + x]!).reduce((a, b) => a + b);
  const last = ltr.width - 4;
  assert.ok(ink(ltr, last) > ink(ltr, 4) * 2, "the vertical stroke is at the right end");
  assert.ok(ink(rtl, 3) > ink(rtl, ltr.width - 5) * 2, "and at the left end when mirrored");
  const total = ltr.data.reduce((a, b) => a + b, 0) / ltr.data.length;
  assert.ok(total > 0.01 && total < 0.3);
});

test("ensemble: per-frame probabilities of the members are averaged", async () => {
  const { createTextRecognizer } = await import("../src/text/textRecognizer.ts");
  const itos = ["<blank>", "a", "b"];
  // two "models" that disagree on the middle frame; the average must pick the more certain one
  const frames = (mid: number[]) => [[-0.01, -5, -5], mid, [-0.01, -5, -5]].flat();
  const fake = (lp: number[]) => ({ run: async () => ({ logprobs: { data: Float32Array.from(lp), dims: [1, 3, 3] } }) });
  const tensor = (_t: string, data: unknown, dims: readonly number[]) => ({ data, dims });
  const strokes = [{ id: "s0", points: [{ x: 0, y: 0, t: 0 }, { x: 3, y: 30, t: 10 }] }];
  const one = createTextRecognizer({ kind: "lines", session: fake(frames([-3, -0.2, -2])), tensor, itos });
  const two = createTextRecognizer({ kind: "lines", session: fake(frames([-3, -0.2, -2])), tensor, itos,
    members: [fake(frames([-3, -4, -0.02]))] });
  assert.equal((await one.recognize(strokes)).text, "a");
  assert.equal((await two.recognize(strokes)).text, "b");
});
