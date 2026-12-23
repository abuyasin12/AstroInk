import { readFileSync } from "node:fs";
import pg from "pg";
import { deriveState, type InsertOutcome, type RecognitionRow, type RecognitionView, type Repo, type RevisionRow } from "./repo.ts";

/** PostgreSQL storage (schema.sql); same behaviour as MemoryRepo (test/repo.test.ts runs against both). */
export class PgRepo implements Repo {
  private readonly pool: pg.Pool;
  constructor(url: string) {
    this.pool = new pg.Pool({ connectionString: url, max: 8 });
  }

  async migrate(): Promise<void> {
    await this.pool.query(readFileSync(new URL("./schema.sql", import.meta.url), "utf-8"));
  }

  async insertRecognition(r: RecognitionRow): Promise<InsertOutcome> {
    const c = await this.pool.connect();
    try {
      await c.query("BEGIN");
      await c.query("INSERT INTO profiles (client, profile_id) VALUES ($1, $2) ON CONFLICT DO NOTHING", [r.client, r.profileId]);
      const ins = await c.query(
        `INSERT INTO recognitions (id, client, profile_id, script, package, origin, strokes, result, recognized_text,
           confidence, current_text, client_created_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $9, $11) ON CONFLICT (id) DO NOTHING`,
        [r.id, r.client, r.profileId, r.script, r.package, r.origin, JSON.stringify(r.strokes), JSON.stringify(r.result),
         r.result.text, r.result.confidence, r.clientCreatedAt]);
      await c.query("COMMIT");
      if (ins.rowCount) return "created";
      const old = await this.pool.query("SELECT client, profile_id FROM recognitions WHERE id = $1", [r.id]);
      const o = old.rows[0];
      return o && o.client === r.client && o.profile_id === r.profileId ? "exists" : "conflict";
    } catch (e) {
      await c.query("ROLLBACK");
      throw e;
    } finally {
      c.release();
    }
  }

  async insertRevision(client: string, r: RevisionRow): Promise<InsertOutcome> {
    const c = await this.pool.connect();
    try {
      await c.query("BEGIN");
      const rec = await c.query("SELECT recognized_text FROM recognitions WHERE id = $1 AND client = $2 FOR UPDATE",
                                [r.recognitionId, client]);
      if (!rec.rowCount) { await c.query("ROLLBACK"); return "not_found"; }
      const same = await c.query("SELECT recognition_id FROM revisions WHERE id = $1", [r.id]);
      if (same.rowCount) {
        await c.query("ROLLBACK");
        return same.rows[0].recognition_id === r.recognitionId ? "exists" : "conflict";
      }
      const locked = await c.query(
        `SELECT 1 FROM revisions WHERE recognition_id = $1 AND kind IN ('accept', 'reject')
         AND COALESCE(client_created_at, created_at) <= COALESCE($2::timestamptz, now())`,
        [r.recognitionId, r.clientCreatedAt]);
      if (locked.rowCount) { await c.query("ROLLBACK"); return "locked"; }
      const ins = await c.query(
        `INSERT INTO revisions (id, recognition_id, kind, text, detail, client_created_at)
         VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (id) DO NOTHING`,
        [r.id, r.recognitionId, r.kind, r.text, r.detail === undefined ? null : JSON.stringify(r.detail), r.clientCreatedAt]);
      if (!ins.rowCount) {
        const old = await c.query("SELECT recognition_id FROM revisions WHERE id = $1", [r.id]);
        await c.query("ROLLBACK");
        return old.rows[0]?.recognition_id === r.recognitionId ? "exists" : "conflict";
      }
      const revs = await c.query(
        "SELECT kind, text, COALESCE(client_created_at, created_at) AS at FROM revisions WHERE recognition_id = $1",
        [r.recognitionId]);
      const s = deriveState(rec.rows[0].recognized_text,
                            revs.rows.map((v) => ({ kind: v.kind, text: v.text, at: new Date(v.at).toISOString() })));
      await c.query("UPDATE recognitions SET current_text = $2, accepted_text = $3, status = $4, updated_at = now() WHERE id = $1",
                    [r.recognitionId, s.current, s.accepted, s.status]);
      await c.query("COMMIT");
      return "created";
    } catch (e) {
      await c.query("ROLLBACK");
      throw e;
    } finally {
      c.release();
    }
  }

  private async views(rows: pg.QueryResultRow[], full: boolean): Promise<RecognitionView[]> {
    const revs = full && rows.length
      ? (await this.pool.query(
          `SELECT id, recognition_id, kind, text, detail, client_created_at, created_at FROM revisions
           WHERE recognition_id = ANY($1) ORDER BY COALESCE(client_created_at, created_at)`, [rows.map((r) => r.id)])).rows
      : [];
    const iso = (d: Date | null) => (d ? new Date(d).toISOString() : null);
    return rows.map((r) => ({
      id: r.id, profileId: r.profile_id, script: r.script, package: r.package, origin: r.origin,
      recognizedText: r.recognized_text, confidence: r.confidence, currentText: r.current_text,
      acceptedText: r.accepted_text, status: r.status, createdAt: iso(r.client_created_at ?? r.created_at)!,
      ...(full ? {
        result: r.result, strokes: r.strokes,
        revisions: revs.filter((v) => v.recognition_id === r.id).map((v) => ({
          id: v.id, kind: v.kind, text: v.text, detail: v.detail, clientCreatedAt: iso(v.client_created_at),
          createdAt: iso(v.created_at)!,
        })),
      } : {}),
    }));
  }

  async get(client: string, id: string, full = true) {
    const r = await this.pool.query("SELECT * FROM recognitions WHERE id = $1 AND client = $2", [id, client]);
    return (await this.views(r.rows, full))[0] ?? null;
  }

  async listByProfile(client: string, profileId: string, o: { limit: number; full?: boolean }) {
    const r = await this.pool.query(
      `SELECT * FROM recognitions WHERE client = $1 AND profile_id = $2
       ORDER BY COALESCE(client_created_at, created_at) DESC LIMIT $3`, [client, profileId, o.limit]);
    return this.views(r.rows, o.full ?? false);
  }

  async deleteProfile(client: string, profileId: string) {
    const n = await this.pool.query("SELECT count(*)::int AS n FROM recognitions WHERE client = $1 AND profile_id = $2",
                                    [client, profileId]);
    await this.pool.query("DELETE FROM profiles WHERE client = $1 AND profile_id = $2", [client, profileId]);
    return n.rows[0].n as number;
  }

  async deleteRecognition(client: string, id: string) {
    const r = await this.pool.query("DELETE FROM recognitions WHERE id = $1 AND client = $2", [id, client]);
    return (r.rowCount ?? 0) > 0;
  }

  async close() {
    await this.pool.end();
  }
}
