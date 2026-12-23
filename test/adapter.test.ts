import { test } from "node:test";
import assert from "node:assert/strict";
import { assignStrokes, treeFromPrediction } from "../src/model/adapter.ts";
import { n, PROFILES } from "../src/index.ts";

// Ink "x=1,5" written as: x (strokes 0,1), "=" (strokes 2,3), 1 (4), "," (5), 5 (6).
// Frames 0..13, two per stroke.
const frameStroke = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];
const strokes = [0, 1, 2, 3, 4, 5, 6].map((i) => ({ id: `s${i}`, points: [{ x: i, y: 0 }] }));

test("multi-stroke symbols get all their strokes", () => {
  const tokens = ["x", "=", "1", ",", "5"];
  const frames = [1, 5, 8, 10, 12];
  assert.deepEqual(assignStrokes(tokens, frames, frameStroke), [[0, 1], [2, 3], [4], [5], [6]]);
});

test("invisible tokens get no strokes", () => {
  const tokens = ["x", "^", "{", "2", "}"];
  assert.deepEqual(assignStrokes(tokens, [0, 3, 3, 4, 4], [0, 0, 1, 1, 2]), [[0, 1], [], [], [2], []]);
});

test("prediction becomes a profile-aware tree with source stroke IDs", () => {
  const tree = treeFromPrediction(["x", "=", "1", ",", "5"], [1, 5, 8, 10, 12], frameStroke, strokes, PROFILES.nl);
  assert.deepEqual(tree, n.row(n.id("x", ["s0", "s1"]), n.op("eq", ["s2", "s3"]), n.num("1.5", ["s4", "s5", "s6"])));
});
