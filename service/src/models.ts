import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { loadPackage, SCRIPTS, SHAPES_PACKAGE, type InkRecognizer, type PackageManifest, type Script } from "../../src/index.ts";

/**
 * The model packages on the server (MODELS_DIR = the release directory with one sub-directory per
 * package, each with manifest.json). A package is loaded on first use and kept in memory.
 * Tier choice: "online" (default on the server) falls back to "offline" when a script has no
 * online package (Chinese: the offline model is also the best one). Shapes are built in (no files).
 */
export interface ScriptInfo {
  readonly script: Script;
  readonly packages: readonly { name: string; tier: string; license: string; downloadMb?: number }[];
}

export interface Registry {
  scripts(): ScriptInfo[];
  /** Package manifest and directory for a script and tier, or null when the script is not offered. */
  pick(script: string, tier?: string): { manifest: PackageManifest; dir: string } | null;
  recognizer(name: string): Promise<InkRecognizer>;
}

export function createRegistry(modelsDir: string, threads = 2): Registry {
  const manifests = new Map<string, { manifest: PackageManifest; dir: string }>();
  if (existsSync(modelsDir)) {
    for (const d of readdirSync(modelsDir)) {
      const f = join(modelsDir, d, "manifest.json");
      if (!existsSync(f)) continue;
      const manifest = JSON.parse(readFileSync(f, "utf-8")) as PackageManifest;
      if (SCRIPTS.includes(manifest.script)) manifests.set(manifest.name, { manifest, dir: join(modelsDir, d) });
    }
  }
  if (![...manifests.values()].some((m) => m.manifest.script === "shapes"))
    manifests.set(SHAPES_PACKAGE.name, { manifest: SHAPES_PACKAGE, dir: "" });
  const loaded = new Map<string, Promise<InkRecognizer>>();
  const pick = (script: string, tier = "online") => {
    const all = [...manifests.values()].filter((m) => m.manifest.script === script);
    // Latin: the nc packages are better and the API is non-commercial anyway
    const rank = (m: PackageManifest) => (m.tier === tier ? 0 : 2) + (m.name.includes("-open-") ? 1 : 0);
    return all.sort((a, b) => rank(a.manifest) - rank(b.manifest))[0] ?? null;
  };
  return {
    scripts: () => SCRIPTS.map((script) => ({
      script,
      packages: [...manifests.values()].filter((m) => m.manifest.script === script).map(({ manifest: m }) => ({
        name: m.name, tier: m.tier, license: m.license, downloadMb: (m as { download_mb?: number }).download_mb,
      })),
    })).filter((s) => s.packages.length),
    pick,
    recognizer(name) {
      let p = loaded.get(name);
      if (!p) {
        const entry = manifests.get(name);
        if (!entry) return Promise.reject(new Error(`unknown package ${name}`));
        p = (async () => {
          if (entry.manifest.kind === "shapes") {
            const none = () => { throw new Error("the shape recognizer has no files"); };
            return loadPackage(entry.manifest, { session: none, json: none, tensor: none });
          }
          const ort = await import("onnxruntime-node");
          const opts = { intraOpNumThreads: threads, interOpNumThreads: 1 };
          return loadPackage(entry.manifest, {
            session: async (f) => (await ort.InferenceSession.create(join(entry.dir, f), opts)) as never,
            json: async (f) => {
              const raw = readFileSync(join(entry.dir, f));
              return JSON.parse((f.endsWith(".gz") ? gunzipSync(raw) : raw).toString("utf-8"));
            },
            tensor: (type, data, dims) => new ort.Tensor(type, data as never, [...dims]) as never,
          });
        })();
        p.catch(() => loaded.delete(name));
        loaded.set(name, p);
      }
      return p;
    },
  };
}
