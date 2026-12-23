/**
 * How well does "aanwijzen" (the ink per recognised character or symbol) point at the right ink?
 * Old method (until 2026-11-15) against the new one, on ink where the character of every point is
 * known:
 *   uji-print      words from single letters of UJI Pen Characters v2 (CC BY 4.0), each letter
 *                  scaled to its letter class, half of the i/j/t/f/x dots and crosses written after
 *                  the word (delayed strokes);
 *   latin-cursive  joined-up Latin from the Dancing Script font   } make_font_ink_cases.py: shaped
 *   arabic-ruqaa   Arabic from Aref Ruqaa (ruqʿah handwriting)     } words, thinned to a pen line,
 *   arabic-naskh   Arabic from Amiri (naskh)                       } every point keeps its character
 *   math           school-math test prompts written with the symbol bank's test split
 *                  (make_math_alignment_cases.py).
 * Methods: "old" = the first stroke assignment (text: regions halfway between CTC spikes; math:
 * the token inside a stroke, else the one before); "new strokes" = whole strokes (candidates.ts
 * assignStrokes); "new pieces" = parts of strokes (inkPieces; text only).
 * Scores per character/symbol, on samples the model read exactly right (otherwise there is no
 * truth to compare with): IoU of the points given with its own points; "exact" = IoU 1 (all of its
 * ink and nothing else), "good" = IoU >= 0.8; mean IoU. Characters without own points (the second
 * letter of a font ligature such as لا) are left out.
 * The font sets are font ink, not handwriting; the models read them worse than handwriting, so the
 * scores cover the words read right.
 *
 * Usage (repository root; first python -I training/scripts/make_font_ink_cases.py and
 * make_math_alignment_cases.py):
 *   node training/scripts/eval_stroke_alignment.ts [--n 300] [--sets uji-print,latin-cursive,...]
 *        [--seed 1] [--json analysis/alignment/results.json]
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { gunzipSync } from "node:zlib";
import type { Stroke } from "../../src/contract/ink.ts";
import { type InkResult, loadPackage, type PackageManifest } from "../../src/packages.ts";

const ROOT = new URL("../../", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const ort = createRequire(join(ROOT, "service/package.json"))("onnxruntime-node");
const arg = (k: string, d: string) => { const i = process.argv.indexOf("--" + k); return i > 0 ? process.argv[i + 1]! : d; };
const N = Number(arg("n", "300")), SKIP = Number(arg("skip", "0")), DELAYED = 0.5;
const SETS = arg("sets", "uji-print,latin-cursive,arabic-ruqaa,arabic-naskh,math").split(",").filter(Boolean);
const JSON_OUT = arg("json", "");
let seed = Number(arg("seed", "1"));
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

/** A sample: strokes, the expected text (or symbol tokens), and per stroke per point the character index. */
interface Case { text: string; tokens?: string[]; strokes: Stroke[]; pointChar: number[][] }

// ---------- uji-print ----------
function ujiCases(n: number): Case[] {
  const uji = new Map<string, Map<string, number[][][][]>>();
  const txt = readFileSync(join(ROOT, "data/raw/uji-pen-v2/ujipenchars2.txt"), "latin1").split(String.fromCharCode(13)).join("");
  for (const m of txt.matchAll(/^WORD (\S+) (\S+)\n((?:  .*\n?)+)/gm)) {
    const [, ch, wid, body] = m;
    if (!/^[a-z]$/.test(ch!)) continue;
    const strokes = [...body!.matchAll(/POINTS \d+ # ([\d ]+)/g)].map((p) => {
      const v = p[1]!.trim().split(/\s+/).map(Number), pts: number[][] = [];
      for (let i = 0; i + 1 < v.length; i += 2) pts.push([v[i]!, v[i + 1]!]);
      return pts;
    });
    const w = wid!.replace(/-\d+$/, "");
    if (!uji.has(w)) uji.set(w, new Map());
    const per = uji.get(w)!;
    if (!per.has(ch!)) per.set(ch!, []);
    per.get(ch!)!.push(strokes as never);
  }
  const writers = [...uji.keys()].filter((w) => uji.get(w)!.size === 26);
  if (!writers.length) throw new Error("no UJI writers parsed");
  const WORDS = ("the and that with have this from they will would there their what about which when make like time just know " +
    "take people into year good some could them other than then look only come over think also back after work first well way " +
    "even want because these give most school teacher water house mother father table window garden letter number world " +
    "huis kind boek fiets appel brood juf meester tafel straat vogel zomer winter vriend morgen avond tekst " +
    "schrijven lezen rekenen woord bord krijt pen potlood").split(/\s+/);
  const XH = "acemnorsuvwxz", ASC = "bdfhklt", DESC = "gpqy";
  const boxOf = (c: string): [number, number] => XH.includes(c) ? [-1, 0] : ASC.includes(c) ? [-1.75, 0] : DESC.includes(c) ? [-1, 0.7] :
    c === "i" ? [-1.45, 0] : c === "j" ? [-1.45, 0.7] : [-1, 0];
  const out: Case[] = [];
  for (let i = 0; i < n; i++) {
    const word = WORDS[Math.floor(rnd() * WORDS.length)]!, per = uji.get(writers[Math.floor(rnd() * writers.length)]!)!;
    const h = 40;
    let x = 20, t = 0;
    const main: { pts: number[][]; k: number }[] = [], late: { pts: number[][]; k: number }[] = [];
    [...word].forEach((c, k) => {
      const ss = per.get(c)!, s = ss[Math.floor(rnd() * ss.length)] as unknown as number[][][];
      const all = s.flat();
      const x0 = Math.min(...all.map((p) => p[0]!)), x1 = Math.max(...all.map((p) => p[0]!));
      const y0 = Math.min(...all.map((p) => p[1]!)), y1 = Math.max(...all.map((p) => p[1]!));
      const [top, bot] = boxOf(c), sc = ((bot - top) * h) / Math.max(1, y1 - y0);
      s.forEach((st, j) => {
        const pts = st.map(([px, py]) => [x + (px! - x0) * sc, 100 + top * h + (py! - y0) * sc]);
        const isLate = "ijtfx".includes(c) && s.length >= 2 && j === s.length - 1 && rnd() < DELAYED;
        (isLate ? late : main).push({ pts, k });
      });
      x += (x1 - x0) * sc + h * 0.25;
    });
    const strokes: Stroke[] = [], pointChar: number[][] = [];
    for (const s of [...main, ...late]) {
      strokes.push({ id: "s" + strokes.length, points: s.pts.map(([px, py]) => ({ x: px!, y: py!, t: (t += 10) })) });
      pointChar.push(s.pts.map(() => s.k));
    }
    out.push({ text: word, strokes, pointChar });
  }
  return out;
}

const readJsonl = (f: string) => readFileSync(join(ROOT, f), "utf-8").trim().split("\n").map((l) => JSON.parse(l));
function caseSet(name: string): Case[] {
  if (name === "uji-print") return ujiCases(N);
  if (name === "math") {
    return readJsonl("runs/alignment/math_cases.jsonl").slice(SKIP, SKIP + N).map((c) => ({
      text: c.latex, tokens: c.tokens, strokes: c.strokes,
      pointChar: c.strokes.map((s: Stroke, i: number) => s.points.map(() => c.owner[i])) }));
  }
  const file = `runs/alignment/${name.replace("-", "_")}.jsonl`;
  if (!existsSync(join(ROOT, file))) throw new Error(`${file} missing: run make_font_ink_cases.py`);
  return readJsonl(file).slice(SKIP, SKIP + N).map((c) => ({ text: c.text, strokes: c.strokes, pointChar: c.pointChar }));
}
const PACKAGES: Record<string, string[]> = {
  "uji-print": ["latin-nc-online", "latin-nc-offline", "latin-open-offline", "french-online"],
  "latin-cursive": ["latin-nc-online", "latin-nc-offline", "latin-open-offline", "french-online"],
  "arabic-ruqaa": ["arabic-online", "arabic-offline"],
  "arabic-naskh": ["arabic-online", "arabic-offline"],
  "math": ["math-online", "math-offline"],
};

// ---------- models ----------
async function load(name: string, alignment: "regions" | "strokes") {
  const dir = join(ROOT, "runs/release/text", name);
  const m = JSON.parse(readFileSync(join(dir, "manifest.json"), "utf-8")) as PackageManifest;
  const opts = { intraOpNumThreads: 4, interOpNumThreads: 1 };
  return loadPackage(m, {
    session: async (f) => (await ort.InferenceSession.create(join(dir, f), opts)) as never,
    json: async (f) => { const raw = readFileSync(join(dir, f)); return JSON.parse((f.endsWith(".gz") ? gunzipSync(raw) : raw).toString("utf-8")); },
    tensor: (type, data, dims) => new ort.Tensor(type, data as never, [...dims]) as never,
  }, { alignment });
}

// ---------- scoring ----------
interface Score { units: number; exact: number; good: number; iou: number }
const score = (): Score => ({ units: 0, exact: 0, good: 0, iou: 0 });
type Given = { strokeId: string; from: number; to: number }[];
/** Per unit (character / symbol, in order) the ink given; compared with the truth of case c. */
function add(sc: Score, c: Case, given: Given[]) {
  const truth = new Map<number, Set<string>>();
  c.pointChar.forEach((labs, s) => labs.forEach((k, i) => {
    if (!truth.has(k)) truth.set(k, new Set());
    truth.get(k)!.add(`${s}:${i}`);
  }));
  const index = new Map(c.strokes.map((s, i) => [s.id, i]));
  given.forEach((pieces, k) => {
    const own = truth.get(k);
    if (!own) return; // ligature: no own points
    const got = new Set<string>();
    for (const p of pieces) { const s = index.get(p.strokeId)!; for (let i = p.from; i <= p.to; i++) got.add(`${s}:${i}`); }
    let inter = 0;
    for (const x of got) if (own.has(x)) inter++;
    const iou = inter / (got.size + own.size - inter || 1);
    sc.units++; sc.iou += iou;
    if (iou >= 0.999999) sc.exact++;
    if (iou >= 0.8) sc.good++;
  });
}
const wholeStrokes = (c: Case, ids: readonly string[]): Given =>
  ids.map((id) => ({ strokeId: id, from: 0, to: c.strokes.find((s) => s.id === id)!.points.length - 1 }));
function units(r: InkResult, c: Case, pieces: boolean): Given[] | null {
  if (r.symbols) {
    if (r.symbols.map((s) => s.token).join(" ") !== c.tokens!.join(" ")) return null;
    return r.symbols.map((s) => wholeStrokes(c, s.strokeIds));
  }
  if (r.text !== c.text) return null;
  const chars = (r.words ?? []).flatMap((w) => w.chars);
  return chars.map((ch) => (pieces && ch.ink ? [...ch.ink] : wholeStrokes(c, ch.strokeIds)));
}

const pc = (a: number, b: number) => (b ? ((100 * a) / b).toFixed(1) + "%" : "-");
const results: Record<string, unknown>[] = [];
console.log("set | model | read right | method | units | exact | good (IoU>=0.8) | mean IoU");
for (const set of SETS) {
  const cases = caseSet(set);
  for (const name of PACKAGES[set]!) {
    const old = await load(name, "regions"), cur = await load(name, "strokes");
    const s = { old: score(), strokes: score(), pieces: score() };
    let right = 0;
    for (const c of cases) {
      const a = units(await old.recognize(c.strokes), c, false);
      const r = await cur.recognize(c.strokes);
      const b = units(r, c, false), p = units(r, c, true);
      if (!a || !b || !p) continue;
      right++;
      add(s.old, c, a); add(s.strokes, c, b);
      if (!r.symbols) add(s.pieces, c, p);
    }
    const rows: [string, Score][] = [["old", s.old], ["new strokes", s.strokes], ...(s.pieces.units ? [["new pieces", s.pieces] as [string, Score]] : [])];
    for (const [method, t] of rows) {
      console.log(`${set} | ${name} | ${right}/${cases.length} | ${method} | ${t.units} | ${pc(t.exact, t.units)} | ${pc(t.good, t.units)} | ${(t.iou / (t.units || 1)).toFixed(3)}`);
      results.push({ set, model: name, readRight: right, samples: cases.length, method, units: t.units,
        exact: +(t.exact / (t.units || 1)).toFixed(4), good: +(t.good / (t.units || 1)).toFixed(4), meanIou: +(t.iou / (t.units || 1)).toFixed(4) });
    }
  }
}
if (JSON_OUT) {
  mkdirSync(dirname(join(ROOT, JSON_OUT)), { recursive: true });
  writeFileSync(join(ROOT, JSON_OUT), JSON.stringify({ date: new Date().toISOString().slice(0, 10), n: N, delayed: DELAYED, results }, null, 1) + "\n");
}
