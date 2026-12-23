"""Character n-gram language model and CTC prefix beam search with LM fusion (2026-11-14).

For the line-image recognizers (Arabic, French), whose greedy CTC output has many small errors
spread over the words (Arabic: 5.8% CER but 25% WER). The LM is an interpolated Witten-Bell
n-gram over the model's own alphabet, trained on plain text (e.g. a Wikipedia shard); characters
outside the alphabet are dropped from the text.

Decoding: standard CTC prefix beam search (Hannun et al. 2014); every time a character is added
the score gains  alpha * log P_lm(char | context) + beta  (beta offsets the LM's bias towards
short outputs). alpha and beta are tuned on the dev sets.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

BOS = "\x02"
EOS = "\x03"


class CharNgram:
    def __init__(self, order: int = 6):
        self.order = order
        self.counts: list[dict] = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        self.vocab: set[str] = set()
        self._cache: dict = {}

    def train(self, lines, alphabet: set[str]) -> "CharNgram":
        self.vocab = set(alphabet) | {EOS}
        n = self.order
        for line in lines:
            s = BOS * (n - 1) + "".join(c for c in line if c in alphabet) + EOS
            for i in range(n - 1, len(s)):
                c = s[i]
                for k in range(n):  # k = context length
                    self.counts[k][s[i - k:i]][c] += 1
        # freeze: totals and type counts per context
        self.tot = [{h: sum(d.values()) for h, d in ck.items()} for ck in self.counts]
        self.types = [{h: len(d) for h, d in ck.items()} for ck in self.counts]
        self.counts = [{h: dict(d) for h, d in ck.items()} for ck in self.counts]
        return self

    def size(self) -> int:
        """Number of stored (context, char) counts: the size of the model in a compact format
        (about 8 bytes per entry), i.e. its download size in the browser."""
        return sum(len(d) for ck in self.counts for d in ck.values())

    def prune(self, max_entries: int) -> "CharNgram":
        """Keep the most frequent (context, char) counts of order >= 2 until the model has at
        most max_entries entries (browser budget: a few MB). Context totals stay those of the full
        model, so a pruned char falls back to the lower orders (Witten-Bell backoff mass)."""
        low = sum(len(d) for k in (0, 1) for d in self.counts[k].values())
        rest = sorted((cnt for k in range(2, self.order) for d in self.counts[k].values() for cnt in d.values()),
                      reverse=True)
        keep = max(max_entries - low, 0)
        if keep < len(rest):
            thr = rest[keep] + 1 if keep else float("inf")
            for k in range(2, self.order):
                ck = {}
                for h, d in self.counts[k].items():
                    dd = {c: n for c, n in d.items() if n >= thr}
                    if dd:
                        ck[h] = dd
                    else:  # whole context gone: back off entirely
                        self.tot[k].pop(h, None)
                        self.types[k].pop(h, None)
                self.counts[k] = ck
        self._cache = {}
        return self

    def prob(self, ctx: str, c: str) -> float:
        key = (ctx[-(self.order - 1):], c)
        p = self._cache.get(key)
        if p is not None:
            return p
        p = 1.0 / max(len(self.vocab), 1)
        h = key[0]
        for k in range(0, self.order):
            hk = h[len(h) - k:] if k else ""
            if len(hk) < k:
                break
            t = self.tot[k].get(hk)
            if not t:
                continue
            u = self.types[k][hk]
            lam = t / (t + u)
            p = lam * self.counts[k][hk].get(c, 0) / t + (1 - lam) * p
        if len(self._cache) < 5_000_000:
            self._cache[key] = p
        return p

    def logp(self, ctx: str, c: str) -> float:
        return math.log(max(self.prob(ctx, c), 1e-12))


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def ctc_beam_lm(logp: np.ndarray, itos: list[str], lm: CharNgram | None, alpha: float = 0.5,
                beta: float = 1.0, beam: int = 16, prune: float = -12.0, rtl_ctx: bool = False) -> str:
    """logp: (T, V) log-probs, index 0 = blank, or (values, indices) of the top-K per frame.
    Returns the best label string (CTC order).

    The LM context is the prefix itself (left to right in CTC order). For the mirrored Arabic
    images that is the logical order except inside digit/Latin runs, which the LM rarely sees."""
    sparse = isinstance(logp, tuple)  # (values (T, K), indices (T, K)): top-K per frame (large alphabets)
    T = logp[0].shape[0] if sparse else logp.shape[0]
    beams = {"": (0.0, -math.inf)}  # prefix -> (log p ending in blank, log p ending in non-blank)
    lm_score = {"": 0.0}
    for t in range(T):
        if sparse:
            vals, idx = logp[0][t], logp[1][t]
            keep = vals > prune
            cand = idx[keep].tolist()
            row = dict(zip(cand, vals[keep].tolist()))
        else:
            row = logp[t]
            cand = np.nonzero(row > prune)[0].tolist()
        nxt: dict = defaultdict(lambda: [-math.inf, -math.inf])
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            for v in cand:
                p = float(row[v])
                if v == 0:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], total + p)
                    continue
                c = itos[v]
                last = prefix[-1] if prefix else None
                np_ = prefix + c
                if np_ not in lm_score:
                    lm_score[np_] = lm_score[prefix] + (alpha * lm.logp(BOS * 8 + prefix, c) + beta if lm else 0.0)
                e = nxt[np_]
                if c == last:
                    e[1] = _lse(e[1], pb + p)          # repeated char needs a blank in between
                    s = nxt[prefix]
                    s[1] = _lse(s[1], pnb + p)          # collapse into the same prefix
                else:
                    e[1] = _lse(e[1], total + p)
        scored = sorted(nxt.items(), key=lambda kv: _lse(*kv[1]) + lm_score[kv[0]], reverse=True)[:beam]
        beams = {k: (v[0], v[1]) for k, v in scored}
    best = max(beams.items(), key=lambda kv: _lse(*kv[1]) + lm_score[kv[0]] +
               (alpha * lm.logp(BOS * 8 + kv[0], EOS) if lm else 0.0))
    return best[0]
