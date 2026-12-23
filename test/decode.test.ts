import { test } from "node:test";
import assert from "node:assert/strict";
import { constrainCtc, ctcPrefixBeam, type CtcMatrix } from "../src/model/decode.ts";

// V = 4: 0 blank, 1 "a", 2 "b", 3 "c". The unconstrained best path reads "a b".
function matrix(rows: number[][]): CtcMatrix {
  const T = rows.length, V = rows[0]!.length;
  const data = new Float32Array(T * V);
  rows.forEach((r, t) => { const z = Math.log(r.reduce((s, x) => s + x, 0)); r.forEach((x, v) => { data[t * V + v] = Math.log(x) - z; }); });
  return { data, T, V };
}
const base = matrix([
  [0.1, 0.8, 0.05, 0.05], [0.8, 0.1, 0.05, 0.05], [0.1, 0.05, 0.8, 0.05], [0.1, 0.05, 0.8, 0.05], [0.9, 0.04, 0.03, 0.03],
]);

test("without corrections the best CTC hypothesis is 'a b'", () => {
  assert.deepEqual(ctcPrefixBeam(base, 0)[0]!.tokens, [1, 2]);
});

test("a symbol correction is a constraint: frames 2-3 must be 'c', emitted once", () => {
  const constrained = constrainCtc(base, [{ token: 3, frames: [2, 3] }], 0);
  assert.deepEqual(ctcPrefixBeam(constrained, 0)[0]!.tokens, [1, 3]);
  assert.equal(base.data[2 * 4 + 2]! > -1, true, "input matrix is not modified");
});

test("a non-contiguous group emits its symbol once (later runs only blank)", () => {
  const constrained = constrainCtc(base, [{ token: 3, frames: [0, 3] }], 0);
  const best = ctcPrefixBeam(constrained, 0)[0]!.tokens;
  assert.equal(best.filter((k) => k === 3).length, 1);
  assert.deepEqual(best, [3, 2]);
});
