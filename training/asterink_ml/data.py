"""Datasets, augmentation and length-bucketed batching for training."""
from __future__ import annotations

import random
from typing import Iterator, Sequence

import numpy as np
import torch

from .cache import CachedSplit
from .vocab import Vocab


# log_dt feature of a steady writer (MathWriting train medians: 14 ms per resampling step,
# 230 ms between strokes); see training/scripts/build_crohme_cache.py.
STEADY_LOG_DT = (float(np.log1p(14.0) / 5.0), float(np.log1p(230.0) / 5.0))


def constant_time(feats: np.ndarray) -> np.ndarray:
    """Replace the time feature by that of a steady writer (time augmentation).

    Devices without usable timestamps (CROHME InkML, coalesced pointer events) give no pauses;
    a model that only ever saw real timing reads that as one long stroke of dots.
    """
    f = feats.copy()
    f[:, 6] = np.where(f[:, 4] > 0.5, STEADY_LOG_DT[1], STEADY_LOG_DT[0])
    f[0, 6] = 0.0
    return f


def augment(feats: np.ndarray, stroke: np.ndarray, rng: random.Random) -> np.ndarray:
    """Random affine distortion of the point coordinates (in letter-height units).

    Scale, aspect ratio, slant (shear), small rotation and a small random offset per
    stroke. dx/dy are recomputed from the distorted coordinates.
    """
    f = feats.copy()
    s = rng.uniform(0.85, 1.15)
    a = rng.uniform(0.9, 1.1)
    shear = rng.uniform(-0.25, 0.25)
    rot = np.deg2rad(rng.uniform(-5, 5))
    m = np.array([[s * a, s * shear], [0.0, s / a]]) @ np.array(
        [[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    xy = f[:, :2] @ m.T
    n_str = int(stroke.max()) + 1 if len(stroke) else 0
    if n_str:
        jitter = np.asarray([[rng.gauss(0, 0.03), rng.gauss(0, 0.03)] for _ in range(n_str)])
        xy = xy + jitter[stroke]
    f[:, :2] = xy
    f[:, 2:4] = np.diff(xy, axis=0, prepend=xy[:1])
    return f


class InkDataset:
    def __init__(self, split: CachedSplit, vocab: Vocab, indices: Sequence[int] | None = None,
                 max_points: int = 1024, max_tokens: int = 200, augment: bool = False, seed: int = 0,
                 time_dropout: float = 0.0):
        self.split, self.vocab, self.aug = split, vocab, augment
        self.time_dropout = time_dropout
        self.rng = random.Random(seed)
        idx = range(len(split)) if indices is None else indices
        self.indices = [i for i in idx if 0 < split.length(i) <= max_points]
        self.max_tokens = max_tokens

    def __len__(self) -> int:
        return len(self.indices)

    def lengths(self) -> list[int]:
        return [self.split.length(i) for i in self.indices]

    def get(self, k: int):
        s = self.split[self.indices[k]]
        feats = augment(s.feats, s.stroke, self.rng) if self.aug else s.feats
        if self.aug and self.time_dropout and self.rng.random() < self.time_dropout:
            feats = constant_time(feats)
        ids = self.vocab.encode(s.label)[: self.max_tokens]
        return feats, s.stroke.astype(np.int64), ids, s.label, s.id


def bucket_batches(lengths: Sequence[int], max_batch_points: int, shuffle: bool,
                   rng: random.Random, max_batch: int = 256) -> list[list[int]]:
    """Group similar lengths so padding stays small; each batch holds <= max_batch_points (padded)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    if shuffle:  # shuffle within coarse windows to keep batches varied but tight
        win = 2000
        chunks = [order[i:i + win] for i in range(0, len(order), win)]
        for c in chunks:
            rng.shuffle(c)
        order = [i for c in chunks for i in sorted(c, key=lambda j: lengths[j])]
    batches, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and (new_max * (len(cur) + 1) > max_batch_points or len(cur) >= max_batch):
            batches.append(cur); cur, new_max = [], lengths[i]
        cur.append(i); cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(items, pad_id: int) -> dict:
    B = len(items)
    T = max(len(f) for f, *_ in items)
    L = max(max(len(ids) for _, _, ids, *_ in items), 1)
    x = torch.zeros(B, T, items[0][0].shape[1])
    stroke = torch.zeros(B, T, dtype=torch.long)
    tgt = torch.full((B, L), pad_id, dtype=torch.long)
    lengths, tlen, labels, ids_ = [], [], [], []
    for b, (f, s, ids, lab, sid) in enumerate(items):
        x[b, : len(f)] = torch.from_numpy(np.asarray(f, dtype=np.float32))
        stroke[b, : len(s)] = torch.from_numpy(s)
        stroke[b, len(s):] = int(s[-1]) if len(s) else 0
        tgt[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        lengths.append(len(f)); tlen.append(len(ids)); labels.append(lab); ids_.append(sid)
    return {"x": x, "stroke": stroke, "lengths": torch.tensor(lengths), "targets": tgt,
            "target_lengths": torch.tensor(tlen), "labels": labels, "ids": ids_}


def iterate(ds: InkDataset, batches: list[list[int]], pad_id: int) -> Iterator[dict]:
    for b in batches:
        yield collate([ds.get(k) for k in b], pad_id)


class BatchSet(torch.utils.data.Dataset):
    """Pre-planned batches as a map-style dataset, so a DataLoader can build them in worker
    processes. Item i is the collated batch planned[i] = (dataset index, sample indices)."""

    def __init__(self, sets: Sequence[InkDataset], planned: list[tuple[int, list[int]]], pad_id: int):
        self.sets, self.planned, self.pad_id = sets, planned, pad_id

    def __len__(self) -> int:
        return len(self.planned)

    def __getitem__(self, i: int) -> dict:
        k, b = self.planned[i]
        return collate([self.sets[k].get(j) for j in b], self.pad_id)


def seed_worker(worker_id: int) -> None:
    """Give every worker its own augmentation stream (the dataset copies share one seed)."""
    info = torch.utils.data.get_worker_info()
    base = torch.initial_seed() % 2**31
    for ds in getattr(info.dataset, "sets", []):
        ds.rng = random.Random(base + worker_id)
