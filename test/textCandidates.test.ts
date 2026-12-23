import assert from "node:assert/strict";
import { test } from "node:test";
import { ctcBeamLmNBest, ctcSpans, textCandidates } from "../src/index.ts";
import { assignStrokes, inkPieces } from "../src/text/candidates.ts";

const itos = ["<blank>", "a", "o", "c", "t", " ", "1", "2", "ب"];
const V = itos.length;

/** Frames from per-frame probability maps (rest of the mass on blank). */
function matrix(frames: Record<string, number>[]): Float32Array {
  const lp = new Float32Array(frames.length * V);
  frames.forEach((f, t) => {
    const p = new Array(V).fill(1e-4);
    let rest = 1;
    for (const [c, v] of Object.entries(f)) { p[itos.indexOf(c)] = v; rest -= v; }
    p[0] = Math.max(rest, 1e-4);
    const z = p.reduce((a, b) => a + b, 0);
    p.forEach((v, i) => { lp[t * V + i] = Math.log(v / z); });
  });
  return lp;
}

test("CTC spans: the frames where each character is read", () => {
  const lp = matrix([{}, { c: 0.9 }, { c: 0.9 }, {}, { a: 0.9 }, {}, { t: 0.9 }]);
  assert.deepEqual(ctcSpans(lp, 7, V, [3, 1, 4]), [[1, 2], [4, 4], [6, 6]]);
  assert.deepEqual(ctcSpans(lp, 1, V, [3, 1, 4]), []); // too few frames: no alignment
});

test("candidates: per-character top-k, word and line alternatives with probabilities", () => {
  const lp = matrix([{ c: 0.95 }, {}, { a: 0.55, o: 0.4 }, {}, { t: 0.95 }]);
  const nbest = ctcBeamLmNBest(lp, 5, V, itos, { beam: 8 });
  // one stroke per frame, the first stroke assignment ("regions")
  const r = textCandidates({ logp: lp, T: 5, V, itos, nbest, strokeIds: ["f0", "f1", "f2", "f3", "f4"], frameStrokes: (t) => [t],
    alignment: "regions" });
  assert.equal(r.text, "cat");
  assert.equal(r.calibrated, false);
  assert.equal(r.words.length, 1);
  const w = r.words[0]!;
  assert.equal(w.text, "cat");
  assert.equal(w.alternatives[0]?.text, "cot");
  // P(cat) = 0.95 * 0.55 * 0.95 ~ 0.50, P(cot) ~ 0.36, P(ct) ~ 0.05 (blank in the middle)
  assert.ok(Math.abs(w.p - 0.5) < 0.02 && Math.abs(w.alternatives[0]!.p - 0.36) < 0.02, JSON.stringify(r.lines));
  assert.deepEqual(r.lines.map((l) => l.text), ["cat", "cot", "ct", "at", "ca"]); // everything from 1%
  assert.ok(Math.abs(r.confidence - w.p) < 1e-9); // one word: line = word
  const a = w.chars[1]!;
  assert.equal(a.char, "a");
  assert.ok(Math.abs(a.p - 0.55 / 0.95) < 0.01, `p(a) = ${a.p}`);
  assert.equal(a.alternatives[0]?.text, "o");
  assert.ok(Math.abs(a.alternatives[0]!.p - 0.4 / 0.95) < 0.01);
  // regions cover all frames: c [0,1], a [2,3], t [4,4]
  assert.deepEqual(w.chars.map((c) => c.strokeIds), [["f0", "f1"], ["f2", "f3"], ["f4"]]);
  assert.ok(r.lines.reduce((s, l) => s + l.p, 0) <= 1 + 1e-9); // the rest: "at", "ca", ... below 3%
});

test("candidates: words split on spaces, temperature flattens", () => {
  const lp = matrix([{ c: 0.9 }, { a: 0.6, o: 0.35 }, { t: 0.9 }, { " ": 0.9 }, { a: 0.9 }, { t: 0.9 }]);
  const nbest = ctcBeamLmNBest(lp, 6, V, itos, { beam: 8 });
  const sharp = textCandidates({ logp: lp, T: 6, V, itos, nbest });
  assert.deepEqual(sharp.words.map((w) => w.text), ["cat", "at"]);
  assert.deepEqual(sharp.words[1]!.chars.map((c) => c.char), ["a", "t"]);
  const flat = textCandidates({ logp: lp, T: 6, V, itos, nbest, calibration: { charT: 2, seqT: 2, calibrated: true } });
  assert.equal(flat.calibrated, true);
  assert.ok(flat.words[0]!.p < sharp.words[0]!.p);
  assert.ok(flat.words[0]!.chars[1]!.p < sharp.words[0]!.chars[1]!.p);
});

test("candidates: right-to-left text keeps characters with their digits in display order", () => {
  // recognised mirrored: "ب21" displays as "ب12"
  const lp = matrix([{ ب: 0.9 }, { "2": 0.7, "1": 0.2 }, { "1": 0.9 }]);
  const nbest = ctcBeamLmNBest(lp, 3, V, itos, { beam: 8 });
  const r = textCandidates({ logp: lp, T: 3, V, itos, nbest, rtl: true });
  assert.equal(r.text, "ب12");
  assert.deepEqual(r.words[0]!.chars.map((c) => c.char), ["ب", "1", "2"]);
  assert.equal(r.words[0]!.chars[2]!.alternatives[0]?.text, "1");
});

test("a word the beam is sure of still gets alternatives from its letters", () => {
  // one hypothesis only: "cat"; the middle frame also likes "o"
  const itos = ["", "c", "a", "o", "t"], V = 5;
  const rows = [[0.01, 0.97, 0.01, 0.005, 0.005], [0.01, 0.01, 0.6, 0.37, 0.01], [0.01, 0.005, 0.005, 0.01, 0.97]];
  const logp = Float32Array.from(rows.flat().map(Math.log));
  const r = textCandidates({ logp, T: 3, V, itos, nbest: [{ text: "cat", score: 0 }] });
  const w = r.words[0]!;
  assert.equal(w.alternatives[0]?.text, "cot");
  assert.equal(w.alternatives[0]?.via, "letters");
  // P(cot) / P(cat) = p(o) / p(a)
  assert.ok(Math.abs(w.alternatives[0]!.p / w.p - 0.37 / 0.6) < 0.05, JSON.stringify(w));
  assert.ok(w.p + w.alternatives.reduce((t, a) => t + a.p, 0) <= 1 + 1e-9);
});

// Strokes 0..4 over frames (strokes in writing order); "c" = stroke 0, "a" = 1+2, "t" = 3, with
// 3 frames per stroke: stroke s holds frames 3s..3s+2.
const frameOf = (t: number) => [Math.floor(t / 3)];

test("strokes: a model that fires at the end of a character; each stroke to one character", () => {
  // spikes at the last frame of c (2), of a's second stroke (8) and of t (11)
  assert.deepEqual(assignStrokes([[2, 2], [8, 8], [11, 11]], 12, frameOf, 4), [[0], [1, 2], [3]]);
  // the first symbol aligned to frame 0 (as the math model does) still gets only its own stroke
  assert.deepEqual(assignStrokes([[0, 0], [8, 8], [11, 11]], 12, frameOf, 4), [[0], [1, 2], [3]]);
});

test("strokes: a model that fires at the start of a character", () => {
  assert.deepEqual(assignStrokes([[0, 0], [3, 3], [9, 9]], 12, frameOf, 4), [[0], [1, 2], [3]]);
});

test("strokes: a delayed stroke (the cross of the t, written last) goes where it was written", () => {
  // strokes: c (x 0-10), a (x 12-22), t stem (x 25-27), then the t cross (x 22-30) written after
  // the word: frames 9..11, after the last spike
  const boxes = [{ x0: 0, x1: 10 }, { x0: 12, x1: 22 }, { x0: 25, x1: 27 }, { x0: 22, x1: 30 }];
  const frames = (t: number) => [t < 3 ? 0 : t < 6 ? 1 : t < 9 ? 2 : 3];
  assert.deepEqual(assignStrokes([[2, 2], [5, 5], [8, 8]], 12, frames, 4, boxes), [[0], [1], [2, 3]]);
  // without positions it goes to the last character (here also right)
  assert.deepEqual(assignStrokes([[2, 2], [5, 5], [8, 8]], 12, frames, 4), [[0], [1], [2, 3]]);
  // a dot written last above the first letter: placed by position, not by time
  const dotFirst = [{ x0: 0, x1: 10 }, { x0: 12, x1: 22 }, { x0: 25, x1: 27 }, { x0: 4, x1: 6 }];
  assert.deepEqual(assignStrokes([[2, 2], [5, 5], [8, 8]], 12, frames, 4, dotFirst), [[0, 3], [1], [2]]);
});

test("strokes: one stroke holding several letters (joined-up) is shared; every character gets a stroke", () => {
  // one long stroke (frames 0..8) with the spikes of "c" and "a" inside it, then "t"
  const frames = (t: number) => [t <= 8 ? 0 : 1];
  assert.deepEqual(assignStrokes([[3, 3], [8, 8], [11, 11]], 12, frames, 2), [[0], [0], [1]]);
});

test("ink pieces: a joined-up stroke is cut between its letters; a stroke with one letter stays whole", () => {
  // stroke 0 holds "c" and "a" (frames 0..8, 9 points, one per frame), stroke 1 is "t" (frames 9..11)
  const frames = (t: number) => [t <= 8 ? 0 : 1];
  const pointFrames = (s: number) => (s === 0 ? [0, 1, 2, 3, 4, 5, 6, 7, 8] : [9, 10, 11]);
  // a start model: spikes at the start of each letter
  const p = inkPieces([[0, 0], [5, 5], [9, 9]], 12, frames, ["s0", "s1"], pointFrames, undefined, false);
  assert.deepEqual(p, [[{ strokeId: "s0", from: 0, to: 4 }], [{ strokeId: "s0", from: 5, to: 8 }], [{ strokeId: "s1", from: 0, to: 2 }]]);
  // the Arabic line model fires a share into the letter: with a lead the boundary moves back
  const q = inkPieces([[0, 0], [6, 6], [9, 9]], 12, frames, ["s0", "s1"], pointFrames, undefined, false, 0.5);
  assert.deepEqual(q[0], [{ strokeId: "s0", from: 0, to: 2 }]);
  assert.deepEqual(q[1], [{ strokeId: "s0", from: 3, to: 8 }]);
});
