import { test } from "node:test";
import assert from "node:assert/strict";
import { attentionBeamSearch, greedyAttention, type DecoderStep } from "../src/model/decode.ts";

// V = 7: 0 blank, 1 pad, 2 bos, 3 eos, 4 "x", 5 "y", 6 "z". A fake decoder: a table from
// prefix (without BOS) to next-token probabilities.
const ids = { blank: 0, pad: 1, bos: 2, eos: 3 };
function fake(table: Record<string, number[]>): DecoderStep {
  return async (prefixes) => {
    const V = 7, out = new Float32Array(prefixes.length * V);
    prefixes.forEach((p, b) => {
      const probs = table[p.slice(1).join(",")] ?? [0, 0, 0, 1, 0, 0, 0];
      probs.forEach((x, v) => { out[b * V + v] = Math.log(Math.max(x, 1e-9)); });
    });
    return out;
  };
}
// Greedy picks "x" (0.55) and then ends; the path "y z" has the higher total probability.
const table = {
  "": [0, 0, 0, 0, 0.55, 0.45, 0],
  "4": [0, 0, 0, 0.5, 0.25, 0.25, 0],
  "5": [0, 0, 0, 0.0, 0, 0, 1.0],
  "5,6": [0, 0, 0, 1.0, 0, 0, 0],
};

test("beam 1 equals greedy decoding", async () => {
  const g = await greedyAttention(fake(table), ids, 10);
  const b = await attentionBeamSearch(fake(table), ids, 10, { beam: 1 });
  assert.deepEqual(b.tokens, g.tokens);
  assert.deepEqual(b.tokens, [4]);
});

test("a wider beam finds the more probable sequence", async () => {
  const b = await attentionBeamSearch(fake(table), ids, 10, { beam: 2 });
  assert.deepEqual(b.tokens, [5, 6]);  // 0.45 * 1 * 1 > 0.55 * 0.5
  // n-best for formula alternatives: best first, no duplicates
  assert.deepEqual(b.nbest[0]!.tokens, [5, 6]);
  assert.equal(new Set(b.nbest.map((h) => h.tokens.join())).size, b.nbest.length);
  assert.ok(b.nbest.length >= 2 && b.nbest[1]!.score <= b.nbest[0]!.score);
});

test("LM rescoring reorders complete candidates only", async () => {
  const preferX = async (seqs: readonly (readonly number[])[]) => seqs.map((q) => (q[0] === 4 ? 0 : -10));
  const b = await attentionBeamSearch(fake(table), ids, 10, { beam: 2, lm: preferX, lmWeight: 1 });
  assert.deepEqual(b.tokens, [4]);
  const none = async (seqs: readonly (readonly number[])[]) => seqs.map(() => 0);
  const c = await attentionBeamSearch(fake(table), ids, 10, { beam: 2, lm: none, lmWeight: 1 });
  assert.deepEqual(c.tokens, [5, 6], "a neutral LM changes nothing");
});

test("special tokens are never emitted", async () => {
  const bad = { "": [0.6, 0.3, 0.05, 0, 0.05, 0, 0] };  // blank and pad most likely
  const b = await attentionBeamSearch(fake(bad), ids, 5, { beam: 2 });
  assert.ok(b.tokens.every((t) => t >= 4));
});
