"""Hybrid CTC / attention recognizer over ink points (design decision B7).

Encoder: point features -> linear -> conv subsampling (x2) -> stroke-context injection ->
Transformer encoder. Two heads share the encoder:
  - CTC head: per-frame token posteriors. Gives a monotonic alignment from output tokens
    to frames, hence to source strokes (needed for source links and corrections).
  - Attention decoder: autoregressive Transformer decoder, for accuracy.
Training loss: ctc_weight * CTC + (1 - ctc_weight) * label-smoothed cross-entropy.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    n_features: int = 7
    vocab_size: int = 260
    d_model: int = 256
    enc_layers: int = 8
    dec_layers: int = 3
    n_heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.1
    ctc_weight: float = 0.3
    label_smoothing: float = 0.1
    max_len: int = 4096
    max_strokes: int = 256  # = DEFAULT_LIMITS.maxStrokes of the ink contract
    pad_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    # Right-to-left decoder (option 2, report 2026-11-13): the attention decoder learns the
    # reversed token sequence; CTC keeps the normal order (ink is written left to right).
    reverse: bool = False
    # Image view (option 4): the ink is rasterised inside the encoder and a small CNN gives
    # every point the visual context around it, independent of writing order.
    image_view: bool = False
    img_px: int = 8  # pixels per letter height
    img_rows: int = 64  # covers y in [-4, 4) letter heights
    img_cols: int = 1024  # covers x in [0, 128) letter heights

    def to_dict(self) -> dict:
        return asdict(self)


def sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Encoder(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        d = c.d_model
        self.inp = nn.Sequential(nn.Linear(c.n_features, d), nn.GELU(), nn.Linear(d, d))
        self.sub = nn.Conv1d(d, d, kernel_size=5, stride=2, padding=2)
        self.stroke_proj = nn.Linear(d, d)
        self.max_strokes = c.max_strokes
        self.register_buffer("pe", sinusoid(c.max_len, d), persistent=False)
        layer = nn.TransformerEncoderLayer(d, c.n_heads, c.ff_mult * d, c.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, c.enc_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.image = ImageView(c) if c.image_view else None

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, stroke: torch.Tensor):
        """x: (B, T, F); stroke: (B, T) stroke index per point. Returns (B, T', d), mask, T'-lengths, stroke'."""
        # Always append padding points (B17). The subsampling convolution reads 2 points past
        # the end; in a padded training batch those are inp(0), not zeros. Without this, a
        # single unpadded ink (beam search, ONNX/TypeScript) sees different edge values than
        # in training and the encoder output drifts (up to 0.26 on the last frame).
        x = F.pad(x, (0, 0, 0, 4))
        stroke = F.pad(stroke, (0, 4))
        h = self.inp(x)
        if self.image is not None:
            h = h + self.image(x, lengths)
        h = self.sub(h.transpose(1, 2)).transpose(1, 2)
        lengths = (lengths + 1) // 2
        stroke = stroke[:, ::2][:, : h.size(1)]
        T = h.size(1)
        mask = torch.arange(T, device=x.device)[None, :] >= lengths[:, None]  # True = padding
        # Stroke context: add the mean embedding of each point's stroke (pooling per stroke).
        # Written with a one-hot matrix over a fixed maximum number of strokes so that the
        # graph has no data-dependent sizes (ONNX export).
        valid = (~mask).unsqueeze(-1).to(h.dtype)
        onehot = F.one_hot(stroke.clamp(0, self.max_strokes - 1), self.max_strokes).to(h.dtype) * valid  # (B,T,S)
        sums = onehot.transpose(1, 2) @ h  # (B,S,d)
        cnt = onehot.sum(1).unsqueeze(-1).clamp(min=1)  # (B,S,1)
        pooled = onehot @ (sums / cnt)  # (B,T,d)
        h = h + self.stroke_proj(pooled) + self.pe[:T]
        h = self.layers(h, src_key_padding_mask=mask)
        return self.norm(h), mask, lengths, stroke


class ImageView(nn.Module):
    """Rasterise the points into a fixed grid and read a CNN feature map back at every point.

    Points are resampled every 0.15 letter heights, so scattering them (no line drawing) gives
    connected strokes at 8 px per letter height. Only tensor ops with fixed shapes: exportable
    to ONNX (ScatterElements / GatherElements), so the TypeScript runtime needs no change.
    """

    def __init__(self, c: ModelConfig):
        super().__init__()
        self.px, self.H, self.W = c.img_px, c.img_rows, c.img_cols
        ch = 64
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, ch, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=4, dilation=4), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=8, dilation=8), nn.GELU())
        self.proj = nn.Linear(ch, c.d_model)
        # Start as a no-op, so warm-starting from a model without the image view changes
        # nothing at step 0; the CNN still gets gradients through proj's weight.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, W = self.H, self.W
        valid = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).to(x.dtype)
        col = (x[..., 0].float() * self.px).round().clamp(0, W - 1).long()
        row = ((x[..., 1].float() + H / (2 * self.px)) * self.px).round().clamp(0, H - 1).long()
        flat = row * W + col  # (B, T)
        img = torch.zeros(B, H * W, device=x.device, dtype=x.dtype).scatter_add(1, flat, valid)
        img = img.clamp(max=1).view(B, 1, H, W)
        img = F.max_pool2d(img, 3, stride=1, padding=1)  # stroke thickness ~3 px
        fm = self.cnn(img)  # (B, ch, H/4, W/4)
        Wq = fm.size(3)
        idx = (row // 4) * Wq + (col // 4)
        fm = fm.flatten(2).transpose(1, 2)  # (B, H/4*W/4, ch)
        pts = fm.gather(1, idx.unsqueeze(-1).expand(-1, -1, fm.size(-1)))
        return self.proj(pts)


class Decoder(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.emb = nn.Embedding(c.vocab_size, c.d_model, padding_idx=c.pad_id)
        self.register_buffer("pe", sinusoid(512, c.d_model), persistent=False)
        layer = nn.TransformerDecoderLayer(c.d_model, c.n_heads, c.ff_mult * c.d_model, c.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, c.dec_layers)
        self.norm = nn.LayerNorm(c.d_model)
        self.out = nn.Linear(c.d_model, c.vocab_size)
        self.scale = math.sqrt(c.d_model)

    def forward(self, tokens, memory, memory_mask):
        L = tokens.size(1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), 1)
        h = self.emb(tokens) * self.scale + self.pe[:L]
        # tgt_is_causal=True: the mask *is* causal; saying so avoids PyTorch's data-dependent
        # check of the mask, which torch.export (ONNX) cannot trace.
        h = self.layers(h, memory, tgt_mask=causal, tgt_is_causal=True, memory_key_padding_mask=memory_mask)
        return self.out(self.norm(h))


class InkRecognizer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        self.encoder = Encoder(c)
        self.ctc_head = nn.Linear(c.d_model, c.vocab_size)
        self.decoder = Decoder(c)

    def forward(self, x, lengths, stroke, targets, target_lengths):
        """targets: (B, L) token ids without BOS/EOS, padded with pad_id. Returns dict of losses."""
        c = self.cfg
        mem, mask, enc_len, _ = self.encoder(x, lengths, stroke)
        # CTC
        logp = self.ctc_head(mem).log_softmax(-1).transpose(0, 1).float()  # (T, B, V)
        ctc = F.ctc_loss(logp, targets, enc_len, target_lengths, blank=0, reduction="mean",
                         zero_infinity=True)
        # Attention decoder (teacher forcing)
        B = targets.size(0)
        bos = torch.full((B, 1), c.bos_id, dtype=targets.dtype, device=targets.device)
        if c.reverse:  # reverse each target sequence within its length
            L = targets.size(1)
            pos = torch.arange(L, device=targets.device)[None, :]
            src = (target_lengths[:, None] - 1 - pos).clamp(min=0)
            rev = targets.gather(1, src)
            targets = torch.where(pos < target_lengths[:, None], rev, targets)
        dec_in = torch.cat([bos, targets], 1)
        dec_tgt = torch.cat([targets, torch.full_like(bos, c.pad_id)], 1)
        dec_tgt[torch.arange(B), target_lengths] = c.eos_id
        logits = self.decoder(dec_in, mem, mask)
        att = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), dec_tgt.reshape(-1),
                              ignore_index=c.pad_id, label_smoothing=c.label_smoothing)
        loss = c.ctc_weight * ctc + (1 - c.ctc_weight) * att
        return {"loss": loss, "ctc": ctc.detach(), "att": att.detach()}

    @torch.no_grad()
    def greedy(self, x, lengths, stroke, max_out: int = 200):
        """Greedy attention decoding plus greedy CTC decoding. Returns (att_ids, ctc_ids, ctc_frames)."""
        c = self.cfg
        mem, mask, enc_len, stroke_sub = self.encoder(x, lengths, stroke)
        B = x.size(0)
        ys = torch.full((B, 1), c.bos_id, dtype=torch.long, device=x.device)
        done = torch.zeros(B, dtype=torch.bool, device=x.device)
        # A label never has more tokens than encoder frames (CTC constraint), so cap the
        # output length per sample; prevents runaway repetition of an untrained decoder.
        cap = enc_len + 2
        for step in range(min(max_out, int(cap.max()))):
            done |= step >= cap
            nxt = self.decoder(ys, mem, mask)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, c.pad_id), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == c.eos_id
            if bool(done.all()):
                break
        att = [row[1:].tolist() for row in ys]
        if c.reverse:
            att = [list(reversed([t for t in a if t not in (c.eos_id, c.pad_id)])) for a in att]
        best = self.ctc_head(mem).argmax(-1)
        ctc, frames = [], []
        for b in range(B):
            seq, fr, prev = [], [], -1
            for t in range(int(enc_len[b])):
                k = int(best[b, t])
                if k != prev and k != 0:
                    seq.append(k); fr.append(int(stroke_sub[b, t]))
                prev = k
            ctc.append(seq); frames.append(fr)
        return att, ctc, frames
