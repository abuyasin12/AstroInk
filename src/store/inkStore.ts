import type { Stroke } from "../contract/ink.ts";
import type { InkResult } from "../packages.ts";

/**
 * Local store for recognitions and their revisions (edit / accept), so the whiteboard keeps
 * working offline and sends the work to the API (POST /v1/sync) when there is a connection.
 * Every item gets its id on the device (UUID): sending twice never creates duplicates.
 *
 * Backends: IndexedDB in the browser (`indexedDbBackend`), memory for tests (`memoryBackend`).
 */
export interface LocalRecognition {
  readonly id: string;
  readonly profileId: string;
  readonly script: string;
  readonly package: string;
  readonly strokes: readonly Stroke[];
  readonly result: InkResult;
  readonly createdAt: string;
  /** Set once the API has it (recognised on the server or synced). */
  syncedAt: string | null;
  /** false: recognised without consent to store; never sent. */
  readonly store: boolean;
}

export interface LocalRevision {
  readonly id: string;
  readonly recognitionId: string;
  /** "accept" and "reject" are final. */
  readonly kind: "edit" | "accept" | "reject";
  readonly text: string;
  readonly detail?: unknown;
  readonly createdAt: string;
  syncedAt: string | null;
}

export interface StoreBackend {
  put(kind: "recognitions" | "revisions", item: LocalRecognition | LocalRevision): Promise<void>;
  all(kind: "recognitions"): Promise<LocalRecognition[]>;
  all(kind: "revisions"): Promise<LocalRevision[]>;
  remove(kind: "recognitions" | "revisions", id: string): Promise<void>;
}

export function memoryBackend(): StoreBackend {
  const data = { recognitions: new Map<string, unknown>(), revisions: new Map<string, unknown>() };
  return {
    async put(kind, item) { data[kind].set(item.id, structuredClone(item)); },
    async all(kind: "recognitions" | "revisions") { return [...data[kind].values()].map((v) => structuredClone(v)) as never; },
    async remove(kind, id) { data[kind].delete(id); },
  };
}

/** IndexedDB (browser): database "asterink-ink" with the object stores "recognitions" and "revisions". */
export function indexedDbBackend(name = "asterink-ink"): StoreBackend {
  const db = new Promise<IDBDatabase>((resolve, reject) => {
    const req = indexedDB.open(name, 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore("recognitions", { keyPath: "id" });
      req.result.createObjectStore("revisions", { keyPath: "id" });
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  const run = <T>(kind: string, mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>) =>
    db.then((d) => new Promise<T>((resolve, reject) => {
      const r = f(d.transaction(kind, mode).objectStore(kind));
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    }));
  return {
    async put(kind, item) { await run(kind, "readwrite", (s) => s.put(item)); },
    all: ((kind: string) => run(kind, "readonly", (s) => s.getAll())) as StoreBackend["all"],
    async remove(kind, id) { await run(kind, "readwrite", (s) => s.delete(id)); },
  };
}

export interface SyncOptions {
  /** e.g. "https://ink.example.org" */
  readonly baseUrl: string;
  readonly apiKey: string;
  readonly fetch?: typeof fetch;
  /** Items per request (the API takes at most 500). */
  readonly batch?: number;
}

export class InkStore {
  private readonly backend: StoreBackend;
  constructor(backend: StoreBackend) { this.backend = backend; }

  /** Keep a recognition made on the device (offline package) or returned by the API (`synced`). */
  async addRecognition(r: Omit<LocalRecognition, "syncedAt" | "createdAt" | "id"> & { id?: string; createdAt?: string },
                       synced = false): Promise<LocalRecognition> {
    const item: LocalRecognition = { ...r, id: r.id ?? crypto.randomUUID(), createdAt: r.createdAt ?? new Date().toISOString(),
      syncedAt: synced ? new Date().toISOString() : null };
    await this.backend.put("recognitions", item);
    return item;
  }

  /** Throws once the recognition is accepted or rejected: both are final. A reject may pass "" as text. */
  async revise(recognitionId: string, kind: "edit" | "accept" | "reject", text: string, detail?: unknown): Promise<LocalRevision> {
    const done = (await this.backend.all("revisions")).find((v) => v.recognitionId === recognitionId && v.kind !== "edit");
    if (done) throw new Error(`This recognition was ${done.kind}ed and can no longer change`);
    const item: LocalRevision = { id: crypto.randomUUID(), recognitionId, kind, text, detail,
      createdAt: new Date().toISOString(), syncedAt: null };
    await this.backend.put("revisions", item);
    return item;
  }

  /** Current state of a recognition from its local revisions (latest one decides, as on the server). */
  async state(recognitionId: string) {
    const rec = (await this.backend.all("recognitions")).find((r) => r.id === recognitionId);
    if (!rec) return null;
    const revs = (await this.backend.all("revisions")).filter((v) => v.recognitionId === recognitionId)
      .sort((a, b) => a.createdAt.localeCompare(b.createdAt));
    let currentText = rec.result.text, acceptedText: string | null = null;
    let status: "recognized" | "edited" | "accepted" | "rejected" = "recognized";
    for (const v of revs) {
      if (v.kind === "reject") { acceptedText = null; status = "rejected"; continue; }
      currentText = v.text;
      [acceptedText, status] = v.kind === "accept" ? [v.text, "accepted"] : [null, "edited"];
    }
    return { recognizedText: rec.result.text, currentText, acceptedText, status };
  }

  async pending(): Promise<{ recognitions: LocalRecognition[]; revisions: LocalRevision[] }> {
    const recs = await this.backend.all("recognitions");
    const noStore = new Set(recs.filter((r) => !r.store).map((r) => r.id));
    return {
      recognitions: recs.filter((r) => r.store && !r.syncedAt),
      revisions: (await this.backend.all("revisions")).filter((v) => !v.syncedAt && !noStore.has(v.recognitionId)),
    };
  }

  /**
   * Send what the API does not have yet. Recognitions go before their revisions. Returns the
   * number sent and the items the API refused (kept locally with their error).
   */
  async sync(o: SyncOptions): Promise<{ sent: number; errors: { id: string; error: string }[] }> {
    const f = o.fetch ?? fetch;
    const size = Math.min(o.batch ?? 200, 500);
    const { recognitions, revisions } = await this.pending();
    const errors: { id: string; error: string }[] = [];
    let sent = 0;
    const post = async (body: unknown) => {
      const r = await f(`${o.baseUrl.replace(/\/$/, "")}/v1/sync`, {
        method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${o.apiKey}` },
        body: JSON.stringify(body),
      });
      if (!r.ok) throw new Error(`sync failed: HTTP ${r.status}`);
      return (await r.json()) as { results: { id: string; outcome: string; error?: string }[] };
    };
    const mark = async (kind: "recognitions" | "revisions", items: (LocalRecognition | LocalRevision)[],
                        results: { id: string; outcome: string; error?: string }[]) => {
      const byId = new Map(results.map((x) => [x.id, x]));
      for (const it of items) {
        const x = byId.get(it.id);
        if (x && (x.outcome === "created" || x.outcome === "exists")) {
          await this.backend.put(kind, { ...it, syncedAt: new Date().toISOString() });
          sent++;
        } else if (x?.outcome === "locked") {
          // accepted earlier: the server keeps the accepted text; do not send this again
          await this.backend.put(kind, { ...it, syncedAt: new Date().toISOString() });
          errors.push({ id: it.id, error: x.error ?? "locked" });
        } else errors.push({ id: it.id, error: x?.error ?? x?.outcome ?? "no answer" });
      }
    };
    for (let i = 0; i < recognitions.length; i += size) {
      const part = recognitions.slice(i, i + size);
      const res = await post({ recognitions: part.map((r) => ({ id: r.id, profileId: r.profileId, script: r.script,
        package: r.package, strokes: r.strokes, result: r.result, createdAt: r.createdAt })) });
      await mark("recognitions", part, res.results);
    }
    for (let i = 0; i < revisions.length; i += size) {
      const part = revisions.slice(i, i + size);
      const res = await post({ revisions: part.map((v) => ({ id: v.id, recognitionId: v.recognitionId, kind: v.kind,
        text: v.text, detail: v.detail ?? null, createdAt: v.createdAt })) });
      await mark("revisions", part, res.results);
    }
    return { sent, errors };
  }

  /** Remove one recognition and its revisions on this device (e.g. after DELETE /v1/recognitions/{id}). */
  async forgetRecognition(id: string): Promise<boolean> {
    if (!(await this.backend.all("recognitions")).some((r) => r.id === id)) return false;
    for (const v of await this.backend.all("revisions")) if (v.recognitionId === id) await this.backend.remove("revisions", v.id);
    await this.backend.remove("recognitions", id);
    return true;
  }

  /** Remove everything of a profile on this device (e.g. after DELETE /v1/profiles/{id}). */
  async forgetProfile(profileId: string): Promise<number> {
    const recs = (await this.backend.all("recognitions")).filter((r) => r.profileId === profileId);
    const ids = new Set(recs.map((r) => r.id));
    for (const v of await this.backend.all("revisions")) if (ids.has(v.recognitionId)) await this.backend.remove("revisions", v.id);
    for (const r of recs) await this.backend.remove("recognitions", r.id);
    return recs.length;
  }
}
