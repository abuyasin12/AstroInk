import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { test } from "node:test";
import { createApp } from "../src/app.ts";
import { MemoryRepo } from "../src/repo.ts";

/** One slot, one place in the queue, a short wait: the API says BUSY or TIMEOUT instead of hanging. */
test("queue limit and per-request timeout", async () => {
  let release!: () => void;
  const gate = new Promise<void>((r) => (release = r));
  const handle = createApp({
    repo: new MemoryRepo(),
    registry: {
      scripts: () => [{ script: "latin", packages: [] }],
      pick: () => ({ manifest: { name: "latin-online" } as never, dir: "" }),
      recognizer: async () => ({ manifest: {} as never, recognize: async () => {
        await gate;
        return { script: "latin", package: "latin-online", text: "kat", confidence: 1, calibrated: false, alternatives: [], ms: 1 } as never;
      } }),
    },
    keys: new Map([["t", createHash("sha256").update("k").digest("hex")]]),
    landingPage: "", concurrency: 1, maxQueue: 1, queueTimeoutMs: 5000,
  });
  const server = createServer((q, s) => void handle(q, s));
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
  const post = (extra: object = {}) => fetch(`${base}/v1/recognitions`, { method: "POST",
    headers: { Authorization: "Bearer k", "Content-Type": "application/json" },
    body: JSON.stringify({ script: "latin", store: false, strokes: [{ id: "a", points: [{ x: 0, y: 0 }] }], ...extra }) });
  try {
    const first = post();                       // takes the slot
    await new Promise((r) => setTimeout(r, 50));
    const t0 = Date.now();
    const timedOut = await post({ timeoutMs: 200 }); // waits in the queue, gives up after 200 ms
    assert.equal(timedOut.status, 503);
    assert.equal(((await timedOut.json()) as any).error.code, "TIMEOUT");
    assert.ok(Date.now() - t0 < 2000);
    const waiting = post();                     // takes the one queue place
    await new Promise((r) => setTimeout(r, 50));
    const busy = await post();
    assert.equal(busy.status, 503);
    assert.equal(((await busy.json()) as any).error.code, "BUSY");
    release();
    assert.equal((await first).status, 200);
    assert.equal((await waiting).status, 200);
  } finally {
    server.close();
  }
});
