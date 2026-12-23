"""Joint CTC/attention beam search and CTC forced alignment (design decision B13).

Method: one-pass hybrid decoding with CTC prefix scores, as described in
S. Watanabe, T. Hori, S. Kim, J. R. Hershey, T. Hayashi, "Hybrid CTC/Attention Architecture
for End-to-End Speech Recognition", IEEE JSTSP 11(8), 2017, Section III-B/Algorithm 2.
Implemented from the paper's description; no code was copied.

Every hypothesis carries CTC forward variables over all encoder frames: r_n[t] (prefix ends
in a non-blank at t) and r_b[t] (prefix ends in a blank at t). Extending a prefix by a token
c gives a CTC *prefix* probability psi; the end symbol gets the full-sequence probability.
A hypothesis is scored as  w * log psi + (1 - w) * log p_att.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

NEG = -1e30


@dataclass
class Hyp:
    tokens: list[int]
    att: float  # cumulative attention log-prob
    ctc: float  # CTC prefix log-prob
    r_n: torch.Tensor  # (T,)
    r_b: torch.Tensor  # (T,)
    score: float = 0.0
    done: bool = False
    frames: list[int] = field(default_factory=list)


def _lse(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(a, b)


def ctc_extend(lp: torch.Tensor, h: Hyp, cands: torch.Tensor, blank: int):
    """CTC prefix scores of h + c for every candidate c.

    lp: (T, V) frame log-probs. Returns psi (K,), r_n (K, T), r_b (K, T).
    """
    T = lp.size(0)
    K = cands.numel()
    last = h.tokens[-1] if h.tokens else None
    lp_c = lp[:, cands].T  # (K, T)
    r_prev = _lse(h.r_n, h.r_b)  # (T,)
    # phi[t]: probability mass of h ending at frame t that may be followed by c at t+1.
    phi = r_prev.unsqueeze(0).repeat(K, 1)
    if last is not None:
        same = cands == last
        phi[same] = h.r_b.unsqueeze(0).expand(int(same.sum()), T)  # repeated token needs a blank
    r_n = torch.full((K, T), NEG)
    r_b = torch.full((K, T), NEG)
    if not h.tokens:
        r_n[:, 0] = lp_c[:, 0]
    psi = r_n[:, 0].clone()
    blank_lp = lp[:, blank]
    for t in range(1, T):
        r_n[:, t] = _lse(r_n[:, t - 1], phi[:, t - 1]) + lp_c[:, t]
        r_b[:, t] = _lse(r_b[:, t - 1], r_n[:, t - 1]) + blank_lp[t]
        psi = _lse(psi, phi[:, t - 1] + lp_c[:, t])
    return psi, r_n, r_b


def initial_hyp(lp: torch.Tensor, blank: int) -> Hyp:
    T = lp.size(0)
    r_b = torch.cumsum(lp[:, blank], 0)
    return Hyp(tokens=[], att=0.0, ctc=0.0, r_n=torch.full((T,), NEG), r_b=r_b)


@torch.no_grad()
def joint_beam_search(model, x, length, stroke, beam: int = 8, ctc_weight: float = 0.3,
                      max_len: int | None = None, cand_per_hyp: int = 12) -> list[int]:
    """Decode one ink (batch size 1). Returns the best token ids (without BOS/EOS)."""
    c = model.cfg
    mem, mask, enc_len, _ = model.encoder(x, length, stroke)
    T = int(enc_len[0])
    mem, mask = mem[:, :T], mask[:, :T]
    lp = model.ctc_head(mem[0]).log_softmax(-1).float().cpu()  # (T, V); CTC prefix sums run on CPU
    blank, eos = 0, c.eos_id
    max_len = min(max_len or T + 2, T + 2)
    hyps = [initial_hyp(lp, blank)]
    finished: list[Hyp] = []
    for _ in range(max_len):
        ys = torch.tensor([[c.bos_id] + h.tokens for h in hyps], dtype=torch.long, device=mem.device)
        att_lp = model.decoder(ys, mem.expand(len(hyps), -1, -1), mask.expand(len(hyps), -1))[:, -1]
        att_lp = att_lp.float().log_softmax(-1).cpu()
        new: list[Hyp] = []
        for i, h in enumerate(hyps):
            top = att_lp[i].topk(cand_per_hyp).indices
            top = top[(top != blank) & (top != c.pad_id) & (top != c.bos_id)]
            if not (top == eos).any():
                top = torch.cat([top, torch.tensor([eos])])
            non_eos = top[top != eos]
            if non_eos.numel():
                psi, r_n, r_b = ctc_extend(lp, h, non_eos, blank)
                for k, tok in enumerate(non_eos.tolist()):
                    a = h.att + float(att_lp[i, tok])
                    p = float(psi[k])
                    new.append(Hyp(h.tokens + [tok], a, p, r_n[k], r_b[k],
                                   score=ctc_weight * p + (1 - ctc_weight) * a))
            p_end = float(_lse(h.r_n[-1], h.r_b[-1]))
            a_end = h.att + float(att_lp[i, eos])
            finished.append(Hyp(h.tokens, a_end, p_end, h.r_n, h.r_b,
                                score=ctc_weight * p_end + (1 - ctc_weight) * a_end, done=True))
        if not new:
            break
        new.sort(key=lambda z: z.score, reverse=True)
        hyps = new[:beam]
        best_done = max(f.score for f in finished)
        if all(h.score < best_done for h in hyps):  # scores only decrease when extending
            break
    best = max(finished, key=lambda z: z.score)
    return best.tokens


def ctc_prefix_beam(lp: torch.Tensor, beam: int = 8, blank: int = 0, prune: float = -12.0):
    """CTC prefix beam search (no decoder). lp: (T, V) log-probs.

    Returns up to `beam` (tokens, log P_ctc(tokens)) pairs, best first. Per frame only
    tokens with log-prob above `prune` are expanded (plus blank).
    """
    T, V = lp.shape
    rows = lp.double().tolist()
    beams = {(): (0.0, NEG)}  # prefix -> (log p ending in blank, log p ending in non-blank)
    for t in range(T):
        row = rows[t]
        cands = [c for c in range(V) if c != blank and row[c] > prune]
        nxt: dict[tuple, list[float]] = {}

        def add(pfx, pb, pnb):
            cur = nxt.setdefault(pfx, [NEG, NEG])
            cur[0], cur[1] = lse(cur[0], pb), lse(cur[1], pnb)

        for pfx, (pb, pnb) in beams.items():
            total = lse(pb, pnb)
            add(pfx, total + row[blank], NEG)
            last = pfx[-1] if pfx else None
            for c in cands:
                lc = row[c]
                if c == last:
                    add(pfx, NEG, pnb + lc)        # repeat without blank: same prefix
                    add(pfx + (c,), NEG, pb + lc)  # repeat after blank: a new token
                else:
                    add(pfx + (c,), NEG, total + lc)
        scored = sorted(nxt.items(), key=lambda kv: -lse(kv[1][0], kv[1][1]))
        beams = {k: (v[0], v[1]) for k, v in scored[:beam]}
    return sorted(((list(k), lse(*v)) for k, v in beams.items()), key=lambda z: -z[1])


def lse(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) for Python floats, with NEG as log(0)."""
    if a <= NEG / 2:
        return b
    if b <= NEG / 2:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


@torch.no_grad()
def greedy_attention(model, mem, mask, max_len: int) -> list[int]:
    """Greedy attention decoding for one ink (mem: (1, T, d))."""
    c = model.cfg
    ys = [c.bos_id]
    for _ in range(max_len):
        inp = torch.tensor([ys], dtype=torch.long, device=mem.device)
        nxt = int(model.decoder(inp, mem, mask)[0, -1].argmax())
        if nxt == c.eos_id:
            break
        ys.append(nxt)
    return ys[1:]


def ctc_logprob(lp: torch.Tensor, tokens: list[int], blank: int = 0) -> float:
    """log P_ctc(tokens) under (T, V) log-probs; NEG when no alignment exists."""
    if not tokens:
        return float(lp[:, blank].sum())
    T = lp.size(0)
    if len(tokens) > T:
        return NEG
    loss = torch.nn.functional.ctc_loss(lp.unsqueeze(1), torch.tensor([tokens]), torch.tensor([T]),
                                        torch.tensor([len(tokens)]), blank=blank, reduction="sum",
                                        zero_infinity=False)
    v = -float(loss)
    return v if math.isfinite(v) else NEG


@torch.no_grad()
def rescore_search(model, x, length, stroke, beam: int = 8, ctc_weight: float = 0.3,
                   add_greedy: bool = False) -> list[int]:
    """CTC prefix beam search, then one teacher-forced decoder pass to rescore the n-best."""
    c = model.cfg
    mem, mask, enc_len, _ = model.encoder(x, length, stroke)
    T = int(enc_len[0])
    mem, mask = mem[:, :T], mask[:, :T]
    lp = model.ctc_head(mem[0]).log_softmax(-1).float().cpu()
    nbest = ctc_prefix_beam(lp, beam=beam)
    if add_greedy:
        # CTC is the weaker head: its n-best often misses the attention decoder's answer.
        # Add the greedy attention hypothesis with its exact CTC score (B17).
        g = greedy_attention(model, mem, mask, T + 2)
        if g not in [tok for tok, _ in nbest]:
            nbest.append((g, ctc_logprob(lp, g)))
    if not nbest:
        return []
    att = attention_scores(model, mem, mask, [tok for tok, _ in nbest])
    scores = [ctc_weight * p + (1 - ctc_weight) * a for (_, p), a in zip(nbest, att)]
    return nbest[max(range(len(scores)), key=scores.__getitem__)][0]


@torch.no_grad()
def attention_scores(model, mem, mask, seqs: list[list[int]]) -> list[float]:
    """log P_att(seq + EOS) for several sequences in one teacher-forced decoder pass."""
    c = model.cfg
    B, L = len(seqs), max(len(s) for s in seqs) + 1
    inp = torch.full((B, L), c.pad_id, dtype=torch.long, device=mem.device)
    tgt = torch.full((B, L), c.pad_id, dtype=torch.long, device=mem.device)
    for b, s in enumerate(seqs):
        inp[b, : len(s) + 1] = torch.tensor([c.bos_id] + s, device=mem.device)
        tgt[b, : len(s) + 1] = torch.tensor(s + [c.eos_id], device=mem.device)
    lp = model.decoder(inp, mem.expand(B, -1, -1), mask.expand(B, -1)).float().log_softmax(-1)
    tok_lp = lp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    tok_lp = tok_lp.masked_fill(tgt == c.pad_id, 0.0)
    return tok_lp.sum(-1).tolist()


def ctc_align(lp: torch.Tensor, tokens: list[int], blank: int = 0) -> list[int]:
    """Viterbi forced alignment: the encoder frame at which each token is emitted.

    lp: (T, V) log-probs. Returns one frame index per token (empty if impossible).
    """
    T = lp.size(0)
    ext = [blank]
    for tok in tokens:
        ext += [tok, blank]
    S = len(ext)
    if not tokens:
        return []
    dp = torch.full((T, S), NEG)
    bp = torch.zeros((T, S), dtype=torch.long)
    dp[0, 0] = lp[0, blank]
    dp[0, 1] = lp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            cands = [(dp[t - 1, s], s)]
            if s >= 1:
                cands.append((dp[t - 1, s - 1], s - 1))
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                cands.append((dp[t - 1, s - 2], s - 2))
            v, arg = max(cands, key=lambda z: float(z[0]))
            dp[t, s] = v + lp[t, ext[s]]
            bp[t, s] = arg
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if float(dp[T - 1, s]) <= NEG / 2:
        return []
    path = [s]
    for t in range(T - 1, 0, -1):
        s = int(bp[t, s]); path.append(s)
    path.reverse()
    frames, seen = [], set()
    for t, s in enumerate(path):
        if s % 2 == 1 and s not in seen:  # first frame of each token state
            seen.add(s); frames.append(t)
    return frames
