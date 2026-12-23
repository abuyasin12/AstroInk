import { createServer } from "node:http";
import { createApp, parseKeys } from "./app.ts";
import { createRegistry } from "./models.ts";
import { PgRepo } from "./pgRepo.ts";
import { MemoryRepo, type Repo } from "./repo.ts";

/**
 * Start-up. Environment:
 *   PORT (8080), MODELS_DIR (/models), DATABASE_URL (postgres://...; without it: in memory, for trials),
 *   API_KEYS ("client=<sha256 hex of the key>"), ALLOWED_ORIGINS (comma separated, CORS),
 *   THREADS (onnxruntime threads per model, 2), CONCURRENCY (parallel recognitions, 2),
 *   MAX_QUEUE (recognitions waiting for a slot, 32), QUEUE_TIMEOUT_MS (longest wait for a slot, 30000),
 *   PRELOAD (comma separated package names to load at start),
 *   DEMO_PER_MINUTE (public try-out on the landing page, recognitions per minute in total; 0 = off).
 */
const env = process.env;
let repo: Repo;
if (env.DATABASE_URL) {
  const pg = new PgRepo(env.DATABASE_URL);
  for (let i = 0; ; i++) {
    try { await pg.migrate(); break; } catch (e) {
      if (i >= 30) throw e;
      console.log("waiting for the database ...");
      await new Promise((r) => setTimeout(r, 2000));
    }
  }
  repo = pg;
} else {
  console.warn("DATABASE_URL not set: storing in memory only");
  repo = new MemoryRepo();
}
const registry = createRegistry(env.MODELS_DIR ?? "/models", Number(env.THREADS ?? 2));
console.log("scripts:", registry.scripts().map((s) => `${s.script} (${s.packages.map((p) => p.name).join(", ")})`).join("; "));
for (const name of (env.PRELOAD ?? "").split(",").filter(Boolean)) await registry.recognizer(name);
const handle = createApp({
  repo, registry, keys: parseKeys(env.API_KEYS ?? ""),
  origins: (env.ALLOWED_ORIGINS ?? "").split(",").map((s) => s.trim()).filter(Boolean),
  concurrency: Number(env.CONCURRENCY ?? 2),
  maxQueue: Number(env.MAX_QUEUE ?? 32),
  queueTimeoutMs: Number(env.QUEUE_TIMEOUT_MS ?? 30000),
  demoPerMinute: Number(env.DEMO_PER_MINUTE ?? 0),
});
const server = createServer((req, res) => void handle(req, res));
server.listen(Number(env.PORT ?? 8080), () => console.log(`AsterInk API listening on ${env.PORT ?? 8080}`));
const stop = () => server.close(() => void repo.close().then(() => process.exit(0)));
process.on("SIGTERM", stop);
process.on("SIGINT", stop);
