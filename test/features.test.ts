import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { computeFeatures, N_FEATURES } from "../src/model/features.ts";

interface Case {
  strokes: (number | null)[][][];
  features: number[][];
  stroke_of_point: number[];
}

const cases = JSON.parse(readFileSync(new URL("./fixtures/features.json", import.meta.url), "utf-8")) as Case[];

test("TypeScript features match the Python training features (float32 tolerance)", () => {
  for (const [k, c] of cases.entries()) {
    const strokes = c.strokes.map((s, i) => ({
      id: `s${i}`,
      points: s.map(([x, y, t]) => (t === null || t === undefined ? { x: x!, y: y! } : { x: x!, y: y!, t })),
    }));
    const f = computeFeatures(strokes);
    assert.equal(f.length, c.features.length, `case ${k}: number of points`);
    assert.deepEqual([...f.strokeOfPoint], c.stroke_of_point, `case ${k}: stroke index`);
    for (let i = 0; i < f.length; i++) {
      for (let j = 0; j < N_FEATURES; j++) {
        const a = f.data[i * N_FEATURES + j]!, b = c.features[i]![j]!;
        assert.ok(Math.abs(a - b) <= 1e-4 * Math.max(1, Math.abs(b)), `case ${k} point ${i} feature ${j}: ${a} vs ${b}`);
      }
    }
  }
});
