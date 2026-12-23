import assert from "node:assert/strict";
import { test } from "node:test";
import { InkStore, memoryBackend } from "../src/store/inkStore.ts";
import type { InkResult } from "../src/packages.ts";

const result = (text: string): InkResult => ({ script: "latin", package: "latin-nc-offline", text, confidence: 0.8,
  calibrated: false, alternatives: [], words: [], strokeAlignment: { method: "test", verified: false }, ms: 1 });
const strokes = [{ id: "s1", points: [{ x: 0, y: 0 }] }];

/** A fake /v1/sync that remembers ids, like the API (idempotent). */
function fakeApi(fail = false) {
  const seen = new Set<string>(), bodies: any[] = [];
  const f = (async (_url: string, init: RequestInit) => {
    if (fail) return new Response("down", { status: 503 });
    const b = JSON.parse(String(init.body));
    bodies.push(b);
    const results = [...(b.recognitions ?? []), ...(b.revisions ?? [])].map((x: any) => {
      if (x.recognitionId && !seen.has(x.recognitionId)) return { id: x.id, outcome: "error", error: "Unknown recognition" };
      const out = seen.has(x.id) ? "exists" : "created";
      seen.add(x.id);
      return { id: x.id, outcome: out };
    });
    return new Response(JSON.stringify({ results }), { status: 200, headers: { "Content-Type": "application/json" } });
  }) as unknown as typeof fetch;
  return { f, bodies };
}

test("offline: recognise, edit, accept locally; local state follows the latest revision", async () => {
  const s = new InkStore(memoryBackend());
  const r = await s.addRecognition({ profileId: "p1", script: "latin", package: "latin-nc-offline", strokes, result: result("kat"), store: true });
  assert.equal((await s.state(r.id))!.status, "recognized");
  await s.revise(r.id, "edit", "kai");
  await new Promise((t) => setTimeout(t, 2));
  await s.revise(r.id, "accept", "kai", { picked: "alternative" });
  assert.deepEqual(await s.state(r.id), { recognizedText: "kat", currentText: "kai", acceptedText: "kai", status: "accepted" });
  await assert.rejects(s.revise(r.id, "edit", "kit"), /accepted/);
});

test("sync sends recognitions before revisions, once; failures stay pending", async () => {
  const s = new InkStore(memoryBackend());
  const r = await s.addRecognition({ profileId: "p1", script: "latin", package: "x", strokes, result: result("kat"), store: true });
  await s.revise(r.id, "accept", "kat");
  const down = await s.sync({ baseUrl: "https://ink.example", apiKey: "k", fetch: fakeApi(true).f }).catch((e) => e);
  assert.ok(down instanceof Error);
  assert.equal((await s.pending()).recognitions.length, 1);
  const api = fakeApi();
  const out = await s.sync({ baseUrl: "https://ink.example/", apiKey: "k", fetch: api.f });
  assert.deepEqual(out, { sent: 2, errors: [] });
  assert.ok(api.bodies[0].recognitions && api.bodies[1].revisions);
  assert.deepEqual(await s.pending(), { recognitions: [], revisions: [] });
  assert.deepEqual(await s.sync({ baseUrl: "https://ink.example", apiKey: "k", fetch: api.f }), { sent: 0, errors: [] });
});

test("without consent (store: false) nothing is sent; forgetting a profile clears the device", async () => {
  const s = new InkStore(memoryBackend());
  const r = await s.addRecognition({ profileId: "p2", script: "math", package: "math-offline", strokes, result: result("x"), store: false });
  await s.revise(r.id, "accept", "x");
  assert.deepEqual(await s.pending(), { recognitions: [], revisions: [] });
  await s.addRecognition({ profileId: "p2", script: "math", package: "math-offline", strokes, result: result("y"), store: true });
  assert.equal(await s.forgetProfile("p2"), 2);
  assert.equal((await s.pending()).recognitions.length, 0);
});

test("a reject is final too; one recognition can be forgotten", async () => {
  const s = new InkStore(memoryBackend());
  const r = await s.addRecognition({ profileId: "p3", script: "latin", package: "x", strokes, result: result("kat"), store: true });
  await s.revise(r.id, "edit", "kot");
  await new Promise((t) => setTimeout(t, 2));
  await s.revise(r.id, "reject", "", { reason: "wrong language" });
  assert.deepEqual(await s.state(r.id), { recognizedText: "kat", currentText: "kot", acceptedText: null, status: "rejected" });
  await assert.rejects(s.revise(r.id, "accept", "kat"), /rejected/);
  assert.equal(await s.forgetRecognition(r.id), true);
  assert.equal(await s.state(r.id), null);
  assert.deepEqual(await s.pending(), { recognitions: [], revisions: [] });
});
