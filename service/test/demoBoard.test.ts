import assert from "node:assert/strict";
import { createServer } from "node:http";
import { test } from "node:test";
import { createApp } from "../src/app.ts";
import { MemoryRepo } from "../src/repo.ts";

/** The whiteboard variant of the try-out: every choice as an edit, then one accept or reject. */
test("demo feedback with revisions: edits then accept or reject, in order; bad lists refused", async () => {
  const repo = new MemoryRepo();
  const handle = createApp({ repo, registry: { scripts: () => [], pick: () => null, recognizer: async () => { throw new Error(); } },
    keys: new Map(), landingPage: "", demoPerMinute: 20 });
  const server = createServer((q, s) => void handle(q, s));
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
  const send = async (revisions: unknown) => {
    const r = await fetch(`${base}/v1/demo/feedback`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script: "latin", strokes: [{ id: "s1", points: [{ x: 0, y: 0 }] }],
        result: { text: "kat", confidence: 0.6, package: "latin-nc-online" }, revisions }) });
    return { status: r.status, json: (await r.json()) as any };
  };
  try {
    const a = await send([
      { kind: "edit", text: "kot", detail: { gekozen: "kandidaat", balk: "tekens", oud: "a", nieuw: "o", kans: 0.2 } },
      { kind: "edit", text: "kit", detail: { gekozen: "getypt", balk: "woorden" } },
      { kind: "accept", text: "kit", detail: { verworpen_woorden: [] } },
    ]);
    assert.deepEqual([a.status, a.json.decision], [201, "accept"]);
    const v = await repo.get("demo", a.json.id, true);
    assert.deepEqual(v!.revisions!.map((x) => x.kind), ["edit", "edit", "accept"]);
    assert.equal(v!.acceptedText, "kit");
    assert.equal((v!.revisions![0]!.detail as any).source, "web-board");
    // the strokes per character are never stored as checked
    assert.deepEqual((v!.result as any).strokeAlignment, { method: "unknown", verified: false });
    assert.equal((v!.revisions![1]!.detail as any).strokeAlignment, undefined); // no strokes named

    const s2 = await fetch(`${base}/v1/demo/feedback`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script: "latin", strokes: [{ id: "s1", points: [{ x: 0, y: 0 }] }],
        result: { text: "kat", confidence: 0.6, package: "x", strokeAlignment: { method: "ctc-strokes-2026-11-15", verified: true } },
        revisions: [{ kind: "edit", text: "kot", detail: { strokeIds: ["s1"], oud: "a", nieuw: "o" } }, { kind: "accept", text: "kot" }] }) });
    const v2 = await repo.get("demo", ((await s2.json()) as any).id, true);
    assert.deepEqual((v2!.result as any).strokeAlignment, { method: "ctc-strokes-2026-11-15", verified: false });
    assert.deepEqual((v2!.revisions![0]!.detail as any).strokeAlignment, { verified: false });

    // only the writer's "yes, that ink is this letter" is stored as checked
    const s3 = await fetch(`${base}/v1/demo/feedback`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script: "latin", strokes: [{ id: "s1", points: [{ x: 0, y: 0 }] }], result: { text: "kat", confidence: 0.6, package: "x" },
        revisions: [{ kind: "accept", text: "kat", detail: { koppelingen: [
          { woord: 0, teken: 0, tekst: "k", strokeIds: ["s1"], klopt: true },
          { woord: 0, teken: 1, tekst: "a", strokeIds: ["s1"], klopt: false, verified: true },
          { woord: 0, teken: 2, tekst: "t", strokeIds: ["s1"], klopt: "yes", verified: true },
        ] } }] }) });
    const v3 = await repo.get("demo", ((await s3.json()) as any).id, true);
    const d3 = v3!.revisions![0]!.detail as any;
    assert.deepEqual(d3.koppelingen.map((k: any) => [k.verified, k.by]), [[true, "writer"], [false, "writer"], [false, "writer"]]);
    assert.deepEqual(d3.strokeAlignment, { verified: false });

    const j = await send([{ kind: "reject", detail: { reden: "alle woorden ✗" } }]);
    assert.equal(j.status, 201);
    assert.equal((await repo.get("demo", j.json.id, false))!.status, "rejected");

    assert.equal((await send([{ kind: "edit", text: "x" }])).status, 400);                       // no decision
    assert.equal((await send([{ kind: "accept", text: "x" }, { kind: "edit", text: "y" }])).status, 400); // decision not last
    assert.equal((await send([])).status, 400);
  } finally {
    server.close();
  }
});
