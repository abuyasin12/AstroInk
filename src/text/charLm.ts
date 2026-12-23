/**
 * Character n-gram language model for text recognition: a port of
 * training/asterink_ml/charlm.py (interpolated Witten-Bell backoff), loaded from the JSON that
 * training/scripts/export_charlm.py writes. Must give the same probabilities as Python
 * (test/textDecode.test.ts, fixture from training/scripts/make_text_fixture.py).
 */

export const BOS = "\u0002";
export const EOS = "\u0003";

/** export_charlm.py format: per context length k, context -> [total, types, {char: count}]. */
export interface CharLmData {
  readonly order: number;
  readonly alphabet: string;
  readonly tables: readonly Readonly<Record<string, readonly [number, number, Readonly<Record<string, number>>]>>[];
}

export class CharLm {
  readonly order: number;
  private readonly tables: CharLmData["tables"];
  private readonly vocabSize: number;
  private readonly cache = new Map<string, number>();

  constructor(data: CharLmData) {
    this.order = data.order;
    this.tables = data.tables;
    this.vocabSize = [...data.alphabet].length + 1; // + EOS
  }

  /** P(c | ctx); ctx is the text so far, padded on the left with BOS. */
  prob(ctx: string, c: string): number {
    const chars = [...ctx];
    const h = chars.slice(Math.max(chars.length - (this.order - 1), 0)).join("");
    const key = `${h}\u0000${c}`;
    const hit = this.cache.get(key);
    if (hit !== undefined) return hit;
    let p = 1 / Math.max(this.vocabSize, 1);
    const hc = [...h];
    for (let k = 0; k < this.order; k++) {
      if (hc.length < k) break;
      const hk = k ? hc.slice(hc.length - k).join("") : "";
      const row = this.tables[k]?.[hk];
      if (!row) continue;
      const [t, u, counts] = row;
      if (!t) continue;
      const lam = t / (t + u);
      p = lam * (counts[c] ?? 0) / t + (1 - lam) * p;
    }
    if (this.cache.size < 2_000_000) this.cache.set(key, p);
    return p;
  }

  logp(ctx: string, c: string): number {
    return Math.log(Math.max(this.prob(ctx, c), 1e-12));
  }
}
