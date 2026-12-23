import { createHash, timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import type { IncomingMessage, ServerResponse } from "node:http";
import { InkValidationError, SCRIPTS, validateInk, type InkResult, type Stroke } from "../../src/index.ts";
import type { Registry } from "./models.ts";
import type { Repo } from "./repo.ts";

/**
 * AsterInk recognition API. Every request names the script to recognise
 * (math, latin, chinese, french, arabic); results carry candidates with percentages per
 * character / word / symbol. Recognitions, edits and acceptances are stored per pseudonymous
 * profile id, unless the client sends "store": false. Offline work from devices comes in through
 * /v1/sync with client-generated ids (idempotent).
 */
export interface AppOptions {
  readonly repo: Repo;
  readonly registry: Pick<Registry, "scripts" | "pick" | "recognizer">;
  /** client name -> sha256 hex of its API key */
  readonly keys: ReadonlyMap<string, string>;
  /** Browser origins allowed to call the API directly (CORS). */
  readonly origins?: readonly string[];
  /** Recognitions running at the same time; the rest wait (default 2). */
  readonly concurrency?: number;
  /** Recognitions that may wait for a slot; more get 503 BUSY (default 32). */
  readonly maxQueue?: number;
  /**
   * Longest time a recognition may wait for a slot, in ms (default 30000). A request can ask for
   * less with "timeoutMs"; past it the API answers 503 TIMEOUT instead of making the caller wait.
   */
  readonly queueTimeoutMs?: number;
  readonly maxBodyBytes?: number;
  readonly landingPage?: string;
  /**
   * Public try-out on the landing page (POST /v1/demo/recognitions, no key): recognitions per
   * minute for all visitors together; nothing is stored. 0 switches it off (default).
   */
  readonly demoPerMinute?: number;
}

class HttpError extends Error {
  readonly status: number;
  readonly code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const PROFILE = /^[A-Za-z0-9._:-]{1,128}$/;

export function parseKeys(spec: string): Map<string, string> {
  // "client=<sha256 hex>,other=<sha256 hex>"
  return new Map(spec.split(",").map((s) => s.trim()).filter(Boolean).map((s) => {
    const [name, hash] = s.split("=");
    if (!name || !/^[0-9a-f]{64}$/i.test(hash ?? "")) throw new Error(`API_KEYS: bad entry for ${name}`);
    return [name, hash!.toLowerCase()];
  }));
}

/**
 * The strokes per character / symbol are never stored as checked: whatever a client sends, the
 * stored result says verified: false (see STROKE_ALIGNMENT), and so does every revision whose
 * detail names strokes. Training must not use them as labels until a person has checked them.
 * The one exception: "koppelingen" in a revision's detail, where the writer answered "is the lit
 * ink this character?". Each gets verified: true only when the answer was yes (klopt: true),
 * with by: "writer"; a "no" is kept as verified: false (useful as a known-wrong example).
 */
export function unverifiedResult<T extends Record<string, unknown>>(r: T): T {
  const a = r.strokeAlignment as { method?: unknown } | undefined;
  return { ...r, strokeAlignment: { method: typeof a?.method === "string" ? a.method : "unknown", verified: false } };
}
export function unverifiedDetail(d: unknown): unknown {
  if (!d || typeof d !== "object" || Array.isArray(d) || !JSON.stringify(d).includes('"strokeIds"')) return d;
  const o = d as Record<string, unknown>;
  const links = Array.isArray(o.koppelingen)
    ? { koppelingen: o.koppelingen.slice(0, 500).map((k) => {
        const x = (k && typeof k === "object" ? k : {}) as Record<string, unknown>;
        return { ...x, klopt: x.klopt === true, verified: x.klopt === true, by: "writer" };
      }) }
    : {};
  return { ...o, ...links, strokeAlignment: { verified: false } };
}

export function createApp(o: AppOptions) {
  const maxBody = o.maxBodyBytes ?? 4_000_000;
  const landing = o.landingPage ?? readFileSync(new URL("../public/index.html", import.meta.url), "utf-8");
  // AsterInk's own code as browser modules (types stripped, imports to .js): the solids' 3D model and drawing
  // for the whiteboard, and LaTeX -> notation tree -> MathML for showing a formula as mathematics
  const LIB = ["shapes/solid3d", "notation/fromLatex", "notation/profiles", "notation/tree", "output/symbols", "output/mathml", "output/latex", "output/mathjson", "compute/plot", "compute/graph"];
  const lib = new Map(LIB.map((f) => [f, stripTypeScriptTypes(readFileSync(new URL(`../../src/${f}.ts`, import.meta.url), "utf-8"))
    .replace(/(from\s+["'][^"']+)\.ts(["'])/g, "$1.js$2")]));
  let running = 0;
  const waiting: (() => void)[] = [];
  const limit = o.concurrency ?? 2;
  const maxQueue = o.maxQueue ?? 32;
  const maxWait = o.queueTimeoutMs ?? 30_000;
  async function slot<T>(f: () => Promise<T>, timeoutMs = maxWait): Promise<T> {
    if (running >= limit) {
      if (waiting.length >= maxQueue) throw new HttpError(503, "BUSY", "Too many recognitions waiting; try again shortly");
      await new Promise<void>((resolve, reject) => {
        const go = () => { clearTimeout(timer); resolve(); };
        const timer = setTimeout(() => {
          const i = waiting.indexOf(go);
          if (i >= 0) waiting.splice(i, 1);
          reject(new HttpError(503, "TIMEOUT", `No free slot within ${timeoutMs} ms; try again shortly`));
        }, timeoutMs);
        waiting.push(go);
      });
    }
    running++;
    try { return await f(); } finally { running--; waiting.shift()?.(); }
  }

  const demoLimit = o.demoPerMinute ?? 0;
  let demoTimes: number[] = [];
  function demoAllowed(): boolean {
    const now = Date.now();
    demoTimes = demoTimes.filter((t) => now - t < 60_000);
    if (demoTimes.length >= demoLimit) return false;
    demoTimes.push(now);
    return true;
  }

  const keyHashes = [...o.keys.entries()].map(([name, hash]) => ({ name, hash: Buffer.from(hash, "hex") }));
  function client(req: IncomingMessage): string {
    const m = /^Bearer (.+)$/.exec(req.headers.authorization ?? "");
    if (!m) throw new HttpError(401, "UNAUTHORIZED", "Missing API key (Authorization: Bearer <key>)");
    const h = createHash("sha256").update(m[1]!).digest();
    const hit = keyHashes.find((k) => timingSafeEqual(k.hash, h));
    if (!hit) throw new HttpError(401, "UNAUTHORIZED", "Unknown API key");
    return hit.name;
  }

  async function body(req: IncomingMessage): Promise<Record<string, unknown>> {
    const chunks: Buffer[] = [];
    let n = 0;
    for await (const c of req) {
      n += (c as Buffer).length;
      if (n > maxBody) throw new HttpError(413, "TOO_LARGE", `Body larger than ${maxBody} bytes`);
      chunks.push(c as Buffer);
    }
    try {
      const v = JSON.parse(Buffer.concat(chunks).toString("utf-8"));
      if (typeof v !== "object" || v === null || Array.isArray(v)) throw new Error();
      return v;
    } catch {
      throw new HttpError(400, "INVALID_JSON", "Body must be a JSON object");
    }
  }

  const str = (v: unknown, name: string, re?: RegExp): string => {
    if (typeof v !== "string" || (re && !re.test(v))) throw new HttpError(400, "INVALID_INPUT", `Invalid or missing "${name}"`);
    return v;
  };
  const time = (v: unknown): string | null => {
    if (v === undefined || v === null) return null;
    const d = new Date(String(v));
    if (isNaN(d.getTime())) throw new HttpError(400, "INVALID_INPUT", "Invalid timestamp");
    return d.toISOString();
  };
  const strokesOf = (v: unknown): readonly Stroke[] => {
    try { return validateInk(v); } catch (e) {
      if (e instanceof InkValidationError) throw new HttpError(400, e.code, e.message);
      throw e;
    }
  };
  const scriptOf = (v: unknown): string => {
    if (typeof v !== "string" || !v)
      throw new HttpError(400, "SCRIPT_REQUIRED", `Choose the script to recognise: "script": one of ${SCRIPTS.join(", ")}`);
    return v;
  };

  async function recognize(c: string, b: Record<string, unknown>) {
    const script = scriptOf(b.script);
    const tier = b.tier === undefined ? "online" : str(b.tier, "tier", /^(online|offline)$/);
    const entry = o.registry.pick(script, tier);
    if (!entry) throw new HttpError(400, "SCRIPT_UNAVAILABLE",
      `No model for "${script}". Available: ${o.registry.scripts().map((s) => s.script).join(", ")}`);
    const strokes = strokesOf(b.strokes);
    const store = b.store !== false;
    const id = b.id === undefined ? crypto.randomUUID() : str(b.id, "id", UUID).toLowerCase();
    const profileId = store ? str(b.profileId, "profileId", PROFILE) : null;
    const rec = await o.registry.recognizer(entry.manifest.name);
    const timeoutMs = b.timeoutMs === undefined ? maxWait
      : Math.min(maxWait, Math.max(100, Number(b.timeoutMs) || maxWait));
    const result: InkResult = await slot(() => rec.recognize(strokes), timeoutMs);
    if (store) {
      const out = await o.repo.insertRecognition({
        id, client: c, profileId: profileId!, script, package: result.package, origin: "server", strokes,
        result: unverifiedResult(result as never), clientCreatedAt: time(b.createdAt),
      });
      if (out === "conflict") throw new HttpError(409, "ID_CONFLICT", "This id is already used");
    }
    return { id, stored: store, ...result };
  }

  type Kind = "edit" | "accept" | "reject";
  async function revise(c: string, recognitionId: string, b: Record<string, unknown>, kind?: Kind) {
    const k = kind ?? str(b.kind, "kind", /^(edit|accept|reject)$/) as Kind;
    const rid = str(recognitionId, "recognitionId", UUID).toLowerCase();
    const out = await o.repo.insertRevision(c, {
      id: b.id === undefined ? crypto.randomUUID() : str(b.id, "id", UUID).toLowerCase(),
      recognitionId: rid,
      // a reject needs no text: the writer's own ink stays
      kind: k, text: k === "reject" && b.text === undefined ? "" : str(b.text, "text"), detail: unverifiedDetail(b.detail ?? null),
      clientCreatedAt: time(b.createdAt),
    });
    if (out === "not_found") throw new HttpError(404, "NOT_FOUND", "Unknown recognition");
    if (out === "conflict") throw new HttpError(409, "ID_CONFLICT", "This id is already used");
    if (out === "locked") {
      const rejected = (await o.repo.get(c, rid, false))?.status === "rejected";
      throw rejected
        ? new HttpError(409, "REJECTED", "This recognition was rejected and can no longer change")
        : new HttpError(409, "ACCEPTED", "This recognition was accepted and can no longer change");
    }
    return out;
  }

  /** Offline work from a device: recognitions made on the device (with their result) and revisions. */
  async function sync(c: string, b: Record<string, unknown>) {
    const recs = Array.isArray(b.recognitions) ? b.recognitions : [];
    const revs = Array.isArray(b.revisions) ? b.revisions : [];
    if (recs.length + revs.length > 500) throw new HttpError(413, "TOO_MANY", "At most 500 items per sync");
    const results: { id: string; outcome: string; error?: string }[] = [];
    for (const r of recs as Record<string, unknown>[]) {
      try {
        const id = str(r.id, "id", UUID).toLowerCase();
        const res = r.result as Record<string, unknown> | undefined;
        if (!res || typeof res.text !== "string") throw new HttpError(400, "INVALID_INPUT", 'Missing "result"');
        const script = scriptOf(r.script);
        if (!SCRIPTS.includes(script as never)) throw new HttpError(400, "INVALID_INPUT", "Unknown script");
        const out = await o.repo.insertRecognition({
          id, client: c, profileId: str(r.profileId, "profileId", PROFILE), script,
          package: str(r.package ?? res.package, "package"), origin: "device", strokes: strokesOf(r.strokes),
          result: unverifiedResult({ ...res, text: res.text, confidence: typeof res.confidence === "number" ? res.confidence : null }),
          clientCreatedAt: time(r.createdAt),
        });
        results.push({ id, outcome: out });
      } catch (e) {
        results.push({ id: String(r?.id), outcome: "error", error: e instanceof Error ? e.message : String(e) });
      }
    }
    for (const r of revs as Record<string, unknown>[]) {
      try {
        results.push({ id: String(r.id), outcome: await revise(c, String(r.recognitionId), r) });
      } catch (e) {
        if (e instanceof HttpError && (e.code === "ACCEPTED" || e.code === "REJECTED")) { results.push({ id: String(r?.id), outcome: "locked", error: e.message }); continue; }
        results.push({ id: String(r?.id), outcome: "error", error: e instanceof Error ? e.message : String(e) });
      }
    }
    return { results };
  }

  /**
   * Feedback from the try-out on the landing page: the visitor corrected the reading by picking
   * candidates and pressed accept (or, in the whiteboard variant, sent its edits and accept or reject). Stored under the client "demo" (no key can read it back) with
   * the choices made, for evaluation and future training. Nothing identifies the visitor.
   */
  async function demoFeedback(b: Record<string, unknown>) {
    const script = scriptOf(b.script);
    if (!SCRIPTS.includes(script as never)) throw new HttpError(400, "INVALID_INPUT", "Unknown script");
    const res = b.result as Record<string, unknown> | undefined;
    if (!res || typeof res !== "object" || typeof res.text !== "string") throw new HttpError(400, "INVALID_INPUT", 'Missing "result"');
    const revs = demoRevisions(b.revisions);
    const accepted = revs ? "" : str(b.acceptedText, "acceptedText");
    if (accepted.length > 2000) throw new HttpError(400, "INVALID_INPUT", "acceptedText too long");
    const id = crypto.randomUUID();
    const out = await o.repo.insertRecognition({
      id, client: "demo", profileId: "web-demo", script, package: str(res.package, "result.package"), origin: "server",
      strokes: strokesOf(b.strokes), result: unverifiedResult({ ...res, text: res.text, confidence: typeof res.confidence === "number" ? res.confidence : null }),
      clientCreatedAt: null,
    });
    if (out !== "created") throw new HttpError(500, "INTERNAL", "Could not store");
    if (revs) {
      // the whiteboard variant: every choice as an edit, then the decision; stored in the order made
      const base = Date.now() - revs.length;
      for (const [i, v] of revs.entries()) {
        await o.repo.insertRevision("demo", { id: crypto.randomUUID(), recognitionId: id, kind: v.kind, text: v.text,
          detail: unverifiedDetail({ source: "web-board", ...v.detail }), clientCreatedAt: new Date(base + i).toISOString() });
      }
      return { id, stored: true, decision: revs.at(-1)!.kind };
    }
    await o.repo.insertRevision("demo", { id: crypto.randomUUID(), recognitionId: id, kind: "accept", text: accepted,
      detail: unverifiedDetail({ source: "web-demo", choices: Array.isArray(b.choices) ? b.choices.slice(0, 500) : [] }), clientCreatedAt: null });
    return { id, stored: true, accepted: true };
  }

  /** "revisions" from the whiteboard variant: edits, ending with exactly one accept or reject. */
  function demoRevisions(v: unknown) {
    if (v === undefined) return null;
    if (!Array.isArray(v) || !v.length || v.length > 500) throw new HttpError(400, "INVALID_INPUT", '"revisions": 1 to 500 items');
    return v.map((r: Record<string, unknown>, i) => {
      const kind = str(r?.kind, "kind", /^(edit|accept|reject)$/) as "edit" | "accept" | "reject";
      if ((kind !== "edit") !== (i === v.length - 1))
        throw new HttpError(400, "INVALID_INPUT", '"revisions" must end with one accept or reject');
      const text = kind === "reject" && r.text === undefined ? "" : str(r.text, "text");
      if (text.length > 2000) throw new HttpError(400, "INVALID_INPUT", "text too long");
      const detail = r.detail && typeof r.detail === "object" && !Array.isArray(r.detail) ? r.detail as Record<string, unknown> : {};
      if (JSON.stringify(detail).length > 50_000) throw new HttpError(400, "INVALID_INPUT", "detail too large");
      return { kind, text, detail };
    });
  }

  function cors(req: IncomingMessage, res: ServerResponse) {
    const origin = req.headers.origin;
    if (origin && o.origins?.includes(origin)) {
      res.setHeader("Access-Control-Allow-Origin", origin);
      res.setHeader("Vary", "Origin");
      res.setHeader("Access-Control-Allow-Headers", "Authorization, Content-Type");
      res.setHeader("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
      res.setHeader("Access-Control-Max-Age", "600");
    }
  }

  return async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const send = (status: number, v: unknown) => {
      res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
      res.end(JSON.stringify(v));
    };
    try {
      cors(req, res);
      const url = new URL(req.url ?? "/", "http://x");
      const p = url.pathname.replace(/\/+$/, "") || "/";
      const m = req.method ?? "GET";
      if (m === "OPTIONS") { res.writeHead(204); res.end(); return; }
      if (m === "GET" && (p === "/" || p === "/privacy" || p === "/terms")) {
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
        res.end(landing);
        return;
      }
      if (m === "GET" && p === "/healthz") return send(200, { ok: true });
      const libFile = p === "/solid3d.js" ? "shapes/solid3d" : p.startsWith("/lib/") && p.endsWith(".js") ? p.slice(5, -3) : null;
      if (m === "GET" && libFile && lib.has(libFile)) {
        // public scripts: any page may load them
        res.writeHead(200, { "Content-Type": "text/javascript; charset=utf-8", "Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*" });
        res.end(lib.get(libFile));
        return;
      }
      if (m === "GET" && p === "/v1/scripts") return send(200, { scripts: o.registry.scripts() });
      if (m === "POST" && p === "/v1/demo/recognitions") {
        if (demoLimit <= 0) throw new HttpError(404, "NOT_FOUND", "No such endpoint");
        const b = await body(req);
        if (!demoAllowed()) throw new HttpError(429, "BUSY", "Too many try-outs right now; try again in a minute");
        const { id: _id, stored: _s, ...result } = await recognize("demo", { script: b.script, tier: b.tier, strokes: b.strokes, store: false });
        return send(200, result);
      }
      if (m === "POST" && p === "/v1/demo/feedback") {
        if (demoLimit <= 0) throw new HttpError(404, "NOT_FOUND", "No such endpoint");
        const b = await body(req);
        if (!demoAllowed()) throw new HttpError(429, "BUSY", "Too many try-outs right now; try again in a minute");
        return send(201, await demoFeedback(b));
      }
      const c = client(req);
      let r: RegExpExecArray | null;
      if (m === "POST" && p === "/v1/recognitions") return send(200, await recognize(c, await body(req)));
      if (m === "POST" && p === "/v1/sync") return send(200, await sync(c, await body(req)));
      if ((r = /^\/v1\/recognitions\/([^/]+)\/(revisions|accept|reject)$/.exec(p)) && m === "POST") {
        const b = await body(req);
        const out = await revise(c, r[1]!, b, r[2] === "revisions" ? undefined : r[2] as Kind);
        return send(out === "created" ? 201 : 200, { outcome: out, recognition: await o.repo.get(c, r[1]!.toLowerCase(), false) });
      }
      if ((r = /^\/v1\/recognitions\/([^/]+)$/.exec(p)) && m === "GET") {
        const v = UUID.test(r[1]!) ? await o.repo.get(c, r[1]!.toLowerCase(), true) : null;
        return v ? send(200, v) : send(404, { error: { code: "NOT_FOUND", message: "Unknown recognition" } });
      }
      if ((r = /^\/v1\/recognitions\/([^/]+)$/.exec(p)) && m === "DELETE") {
        const ok = UUID.test(r[1]!) && await o.repo.deleteRecognition(c, r[1]!.toLowerCase());
        return ok ? send(200, { deleted: true }) : send(404, { error: { code: "NOT_FOUND", message: "Unknown recognition" } });
      }
      if ((r = /^\/v1\/profiles\/([^/]+)\/recognitions$/.exec(p)) && m === "GET") {
        const pid = str(decodeURIComponent(r[1]!), "profileId", PROFILE);
        const lim = Math.min(Math.max(Number(url.searchParams.get("limit") ?? 50) || 50, 1), 500);
        return send(200, { recognitions: await o.repo.listByProfile(c, pid, { limit: lim, full: url.searchParams.get("full") === "1" }) });
      }
      if ((r = /^\/v1\/profiles\/([^/]+)$/.exec(p)) && m === "DELETE") {
        const pid = str(decodeURIComponent(r[1]!), "profileId", PROFILE);
        return send(200, { deletedRecognitions: await o.repo.deleteProfile(c, pid) });
      }
      send(404, { error: { code: "NOT_FOUND", message: "No such endpoint" } });
    } catch (e) {
      if (e instanceof HttpError) return send(e.status, { error: { code: e.code, message: e.message } });
      console.error(e);
      send(500, { error: { code: "INTERNAL", message: "Internal error" } });
    }
  };
}
