import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createServer, type Server } from "node:http";
import { after, before, test } from "node:test";
import type { InkResult } from "../../src/index.ts";
import { createApp } from "../src/app.ts";
import { MemoryRepo, type Repo } from "../src/repo.ts";

/**
 * The API with a fake model and in-memory storage. With TEST_DATABASE_URL set the same tests run
 * against PostgreSQL (on the server, under /opt/test; never locally in Docker).
 */
const KEY = "test-key-123";
let server: Server, base = "", repo: Repo;
const calls: string[] = [];

const fakeResult = (script: string): InkResult => ({
  script: script as InkResult["script"], package: `${script}-online`, text: script === "math" ? "x^{2}" : "kat",
  confidence: 0.7, calibrated: false, alternatives: [{ text: "kai", p: 0.2 }], ms: 1,
  strokeAlignment: { method: "test", verified: false },
  ...(script === "math" ? { symbols: [] } : { words: [{ text: "kat", p: 0.7, alternatives: [{ text: "kai", p: 0.2 }], chars: [] }] }),
});

before(async () => {
  if (process.env.TEST_DATABASE_URL) {
    const { PgRepo } = await import("../src/pgRepo.ts");
    const pg = new PgRepo(process.env.TEST_DATABASE_URL);
    await pg.migrate();
    repo = pg;
  } else repo = new MemoryRepo();
  const handle = createApp({
    repo,
    registry: {
      scripts: () => [{ script: "math", packages: [] }, { script: "latin", packages: [] }],
      pick: (script) => (["math", "latin"].includes(script) ? { manifest: { name: `${script}-online` } as never, dir: "" } : null),
      recognizer: async (name) => ({
        manifest: {} as never,
        recognize: async () => { calls.push(name); return fakeResult(name.split("-")[0]!); },
      }),
    },
    keys: new Map([["board", createHash("sha256").update(KEY).digest("hex")]]),
    origins: ["https://whiteboard.example.org"],
    landingPage: "<h1>AsterInk</h1>",
    demoPerMinute: 3,
  });
  server = createServer((q, s) => void handle(q, s));
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  base = `http://127.0.0.1:${(server.address() as { port: number }).port}`;
});
after(async () => { server.close(); await repo.close(); });

const ink = [{ id: "a", points: [{ x: 0, y: 0 }, { x: 5, y: 5 }] }];
async function call(method: string, path: string, body?: unknown, key: string | null = KEY) {
  const r = await fetch(base + path, {
    method, headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  return { status: r.status, json: r.headers.get("content-type")?.includes("json") ? await r.json() as any : await r.text() };
}
const uuid = () => crypto.randomUUID();
const profile = () => `p-${uuid().slice(0, 8)}`;

test("public: landing page, health, scripts; API key required for the rest", async () => {
  assert.equal((await call("GET", "/", undefined, null)).status, 200);
  assert.equal((await call("GET", "/healthz", undefined, null)).json.ok, true);
  assert.deepEqual((await call("GET", "/v1/scripts", undefined, null)).json.scripts.map((s: any) => s.script), ["math", "latin"]);
  assert.equal((await call("POST", "/v1/recognitions", { script: "latin", strokes: ink }, null)).status, 401);
  assert.equal((await call("POST", "/v1/recognitions", { script: "latin", strokes: ink }, "wrong")).status, 401);
});

test("public: /solid3d.js, the solids' 3D drawing as a browser module, loadable from any page", async () => {
  const r = await fetch(base + "/solid3d.js");
  assert.equal(r.status, 200);
  assert.match(r.headers.get("content-type") ?? "", /javascript/);
  assert.equal(r.headers.get("access-control-allow-origin"), "*");
  const js = await r.text();
  assert.match(js, /export function renderSolid/);
  assert.doesNotMatch(js, /: Model3D|interface Model3D/, "the types are stripped");
  const m = await import("data:text/javascript," + encodeURIComponent(js));
  const d = m.renderSolid({ solid: "cube", center: { x: 0, y: 0 }, dims: { edge: 10 }, yaw: 30, pitch: 20, roll: 0, projection: "orthographic" });
  assert.equal(d.hidden.flat().length, 6, "three hidden edges");
});

test("public: LaTeX to MathML as browser modules (/lib/...), the imports pointing at .js", async () => {
  const r = await fetch(base + "/lib/output/mathml.js");
  assert.equal(r.status, 200);
  const js = await r.text();
  assert.match(js, /from "\.\.\/notation\/profiles\.js"/);
  assert.doesNotMatch(js, /\.ts"/);
  for (const m of ["/lib/output/mathjson.js", "/lib/compute/plot.js", "/lib/compute/graph.js"]) assert.equal((await fetch(base + m)).status, 200, m);
  assert.notEqual((await fetch(base + "/lib/server.js")).status, 200, "only the listed modules");
  assert.notEqual((await fetch(base + "/lib/notation/../../service/src/app.js")).status, 200);
});

test("the script must be chosen, and must be available", async () => {
  const r = await call("POST", "/v1/recognitions", { strokes: ink, profileId: "p1" });
  assert.equal(r.status, 400);
  assert.equal(r.json.error.code, "SCRIPT_REQUIRED");
  assert.match(r.json.error.message, /math, latin, chinese, french, arabic/);
  const u = await call("POST", "/v1/recognitions", { script: "chemistry", strokes: ink, profileId: "p1" });
  assert.equal(u.json.error.code, "SCRIPT_UNAVAILABLE");
  assert.equal((await call("POST", "/v1/recognitions", { script: "latin", strokes: "nope", profileId: "p1" })).status, 400);
});

test("recognise -> edit -> accept, stored per profile; the history is kept", async () => {
  const pid = profile(), id = uuid();
  const r = await call("POST", "/v1/recognitions", { id, script: "latin", strokes: ink, profileId: pid });
  assert.equal(r.status, 200);
  assert.equal(r.json.id, id);
  assert.equal(r.json.text, "kat");
  assert.equal(r.json.words[0].alternatives[0].text, "kai");
  const e = await call("POST", `/v1/recognitions/${id}/revisions`, { id: uuid(), kind: "edit", text: "kai", createdAt: "2026-11-14T10:00:00Z" });
  assert.equal(e.status, 201);
  assert.equal(e.json.recognition.status, "edited");
  const a = await call("POST", `/v1/recognitions/${id}/accept`, { id: uuid(), text: "kai", createdAt: "2026-11-14T10:00:05Z",
    detail: { picked: "word-alternative" } });
  assert.equal(a.json.recognition.status, "accepted");
  assert.equal(a.json.recognition.acceptedText, "kai");
  const g = await call("GET", `/v1/recognitions/${id}`);
  assert.equal(g.json.recognizedText, "kat");
  assert.equal(g.json.currentText, "kai");
  assert.deepEqual(g.json.revisions.map((v: any) => v.kind), ["edit", "accept"]);
  assert.deepEqual(g.json.strokes, ink);
  const l = await call("GET", `/v1/profiles/${pid}/recognitions`);
  assert.equal(l.json.recognitions.length, 1);
  assert.equal(l.json.recognitions[0].strokes, undefined); // only with ?full=1
});

test("store: false recognises without storing; a profile id is then not needed", async () => {
  const r = await call("POST", "/v1/recognitions", { script: "math", strokes: ink, store: false });
  assert.equal(r.status, 200);
  assert.equal(r.json.stored, false);
  assert.equal((await call("GET", `/v1/recognitions/${r.json.id}`)).status, 404);
});

test("offline sync: idempotent, revisions applied in the order the user made them", async () => {
  const pid = profile(), id = uuid(), e1 = uuid(), e2 = uuid();
  const payload = {
    recognitions: [{ id, profileId: pid, script: "arabic", package: "arabic-offline", strokes: ink,
      result: { text: "كتاب", confidence: 0.5, words: [] }, createdAt: "2026-11-14T09:00:00Z" }],
    // arrives out of order: the accept was made after the edit
    revisions: [
      { id: e2, recognitionId: id, kind: "accept", text: "كتب", createdAt: "2026-11-14T09:01:00Z" },
      { id: e1, recognitionId: id, kind: "edit", text: "كتاب!", createdAt: "2026-11-14T09:00:30Z" },
    ],
  };
  const s1 = await call("POST", "/v1/sync", payload);
  assert.deepEqual(s1.json.results.map((r: any) => r.outcome), ["created", "created", "created"]);
  const s2 = await call("POST", "/v1/sync", payload);
  assert.deepEqual(s2.json.results.map((r: any) => r.outcome), ["exists", "exists", "exists"]);
  const g = await call("GET", `/v1/recognitions/${id}`);
  assert.equal(g.json.origin, "device");
  assert.equal(g.json.status, "accepted");
  assert.equal(g.json.acceptedText, "كتب");
  // a revision for an unknown recognition is reported, not fatal
  const s3 = await call("POST", "/v1/sync", { revisions: [{ id: uuid(), recognitionId: uuid(), kind: "edit", text: "x" }] });
  assert.equal(s3.json.results[0].outcome, "error");
});

test("ids belong to their client and profile; deleting a profile removes everything", async () => {
  const pid = profile(), id = uuid();
  await call("POST", "/v1/recognitions", { id, script: "latin", strokes: ink, profileId: pid });
  const clash = await call("POST", "/v1/recognitions", { id, script: "latin", strokes: ink, profileId: profile() });
  assert.equal(clash.status, 409);
  await call("POST", `/v1/recognitions/${id}/accept`, { text: "kat" });
  const again = await call("POST", `/v1/recognitions/${id}/revisions`, { kind: "edit", text: "kit" });
  assert.equal(again.status, 409);
  assert.equal(again.json.error.code, "ACCEPTED");
  const d = await call("DELETE", `/v1/profiles/${pid}`);
  assert.equal(d.json.deletedRecognitions, 1);
  assert.equal((await call("GET", `/v1/recognitions/${id}`)).status, 404);
  assert.equal((await call("GET", `/v1/profiles/${pid}/recognitions`)).json.recognitions.length, 0);
});

test("CORS only for the allowed origins", async () => {
  const ok = await fetch(base + "/v1/scripts", { headers: { Origin: "https://whiteboard.example.org" } });
  assert.equal(ok.headers.get("access-control-allow-origin"), "https://whiteboard.example.org");
  const no = await fetch(base + "/v1/scripts", { headers: { Origin: "https://evil.example" } });
  assert.equal(no.headers.get("access-control-allow-origin"), null);
});

test("public try-out: no key, nothing stored, limited per minute", async () => {
  const r = await call("POST", "/v1/demo/recognitions", { script: "latin", strokes: ink, store: true, profileId: "p-x" }, null);
  assert.equal(r.status, 200);
  assert.equal(r.json.text, "kat");
  assert.equal(r.json.id, undefined);
  assert.equal((await call("GET", "/v1/profiles/p-x/recognitions")).json.recognitions.length, 0);
  assert.equal((await call("POST", "/v1/demo/recognitions", { strokes: ink }, null)).json.error.code, "SCRIPT_REQUIRED");
  const f = await call("POST", "/v1/demo/feedback", { script: "latin", strokes: ink, result: r.json, acceptedText: "kai",
    choices: [{ word: 0, char: 2, from: "t", to: "i", p: 0.2 }] }, null);
  assert.equal(f.status, 201);
  assert.equal(f.json.accepted, true);
  // stored under the demo client: not readable with the client key
  assert.equal((await call("GET", `/v1/recognitions/${f.json.id}`)).status, 404);
  const v = await repo.get("demo", f.json.id, true);
  assert.equal(v?.acceptedText, "kai");
  assert.equal(v?.recognizedText, "kat");
  assert.equal((await call("POST", "/v1/demo/recognitions", { script: "latin", strokes: ink }, null)).status, 429);
});

test("an acceptance is final, but an earlier edit synced later is still kept", async () => {
  const pid = profile(), id = uuid();
  await call("POST", "/v1/sync", { recognitions: [{ id, profileId: pid, script: "latin", package: "latin-offline", strokes: ink,
    result: { text: "kat", confidence: 0.5 }, createdAt: "2026-11-14T09:00:00Z" }] });
  const s = await call("POST", "/v1/sync", { revisions: [
    { id: uuid(), recognitionId: id, kind: "accept", text: "kat", createdAt: "2026-11-14T09:02:00Z" },
    { id: uuid(), recognitionId: id, kind: "edit", text: "kot", createdAt: "2026-11-14T09:01:00Z" },
    { id: uuid(), recognitionId: id, kind: "edit", text: "kit", createdAt: "2026-11-14T09:03:00Z" },
  ] });
  assert.deepEqual(s.json.results.map((r: any) => r.outcome), ["created", "created", "locked"]);
  const g = await call("GET", `/v1/recognitions/${id}`);
  assert.equal(g.json.acceptedText, "kat");
  assert.equal(g.json.revisions.length, 2);
});

test("a reject is final like an accept; nothing is accepted and the text stays", async () => {
  const pid = profile();
  const r = await call("POST", "/v1/recognitions", { script: "latin", profileId: pid, strokes: ink });
  const e = await call("POST", `/v1/recognitions/${r.json.id}/revisions`, { kind: "edit", text: "kot" });
  assert.equal(e.status, 201);
  const j = await call("POST", `/v1/recognitions/${r.json.id}/reject`, { detail: { reason: "wrong language" } });
  assert.equal(j.status, 201);
  assert.deepEqual([j.json.recognition.status, j.json.recognition.currentText, j.json.recognition.acceptedText], ["rejected", "kot", null]);
  const a = await call("POST", `/v1/recognitions/${r.json.id}/accept`, { text: "kat" });
  assert.equal(a.status, 409);
  assert.equal(a.json.error.code, "REJECTED");
  const s = await call("POST", "/v1/sync", { revisions: [{ id: uuid(), recognitionId: r.json.id, kind: "edit", text: "kit" }] });
  assert.equal(s.json.results[0].outcome, "locked");
  const g = await call("GET", `/v1/recognitions/${r.json.id}`);
  assert.deepEqual(g.json.revisions.map((v: any) => v.kind), ["edit", "reject"]);
});

test("one recognition can be deleted (with its revisions); other clients cannot", async () => {
  const pid = profile();
  const r1 = await call("POST", "/v1/recognitions", { script: "latin", profileId: pid, strokes: ink });
  const r2 = await call("POST", "/v1/recognitions", { script: "latin", profileId: pid, strokes: ink });
  await call("POST", `/v1/recognitions/${r1.json.id}/accept`, { text: "kat" });
  assert.equal((await call("DELETE", `/v1/recognitions/${r1.json.id}`, undefined, null)).status, 401);
  const d = await call("DELETE", `/v1/recognitions/${r1.json.id}`);
  assert.deepEqual([d.status, d.json], [200, { deleted: true }]);
  assert.equal((await call("GET", `/v1/recognitions/${r1.json.id}`)).status, 404);
  assert.equal((await call("DELETE", `/v1/recognitions/${r1.json.id}`)).status, 404);
  assert.equal((await call("DELETE", "/v1/recognitions/not-a-uuid")).status, 404);
  const list = await call("GET", `/v1/profiles/${pid}/recognitions`);
  assert.deepEqual(list.json.recognitions.map((x: any) => x.id), [r2.json.id]);
});
