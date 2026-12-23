"""Sharded on-disk cache of preprocessed inks.

Layout per split directory:
    shard_000.feats.npy    float16 (P, N_FEATURES)  point features of all samples in the shard
    shard_000.stroke.npy   int16   (P,)            source stroke index per point
    shard_000.offsets.npy  int64   (S+1,)          sample s spans offsets[s]:offsets[s+1]
    shard_000.meta.jsonl   one {"id", "label", ...} per sample
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def write_shard(directory: Path, index: int, items: list[tuple[dict, np.ndarray, np.ndarray]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"shard_{index:03d}"
    feats = np.concatenate([f for _, f, _ in items]).astype(np.float16) if items else np.zeros((0, 7), np.float16)
    strokes = np.concatenate([s for _, _, s in items]).astype(np.int16) if items else np.zeros(0, np.int16)
    offsets = np.concatenate([[0], np.cumsum([len(f) for _, f, _ in items])]).astype(np.int64)
    np.save(f"{stem}.feats.npy", feats)
    np.save(f"{stem}.stroke.npy", strokes)
    np.save(f"{stem}.offsets.npy", offsets)
    with open(f"{stem}.meta.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for meta, _, _ in items:
            fh.write(json.dumps(meta, ensure_ascii=False) + "\n")


@dataclass
class Sample:
    id: str
    label: str
    feats: np.ndarray  # float32 (n, F)
    stroke: np.ndarray  # int (n,)


class CachedSplit:
    """Random access over all shards of one split (memory-mapped)."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self._shards = []
        self.meta: list[dict] = []
        self._index: list[tuple[int, int]] = []
        for k, off_path in enumerate(sorted(self.dir.glob("shard_*.offsets.npy"))):
            stem = str(off_path)[: -len(".offsets.npy")]
            offsets = np.load(off_path)
            feats = np.load(f"{stem}.feats.npy", mmap_mode="r")
            stroke = np.load(f"{stem}.stroke.npy", mmap_mode="r")
            with open(f"{stem}.meta.jsonl", encoding="utf-8") as fh:
                metas = [json.loads(line) for line in fh]
            self._shards.append((offsets, feats, stroke))
            self.meta.extend(metas)
            self._index.extend((k, j) for j in range(len(metas)))

    def __len__(self) -> int:
        return len(self._index)

    # Worker processes started with "spawn" (Windows, macOS) receive a pickled copy: send only
    # the directory and reopen the memory maps there, instead of copying gigabytes of features.
    def __getstate__(self) -> dict:
        return {"dir": self.dir}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["dir"])

    def length(self, i: int) -> int:
        k, j = self._index[i]
        off = self._shards[k][0]
        return int(off[j + 1] - off[j])

    def __getitem__(self, i: int) -> Sample:
        k, j = self._index[i]
        off, feats, stroke = self._shards[k]
        a, b = off[j], off[j + 1]
        m = self.meta[i]
        return Sample(m["id"], m["label"], np.asarray(feats[a:b], dtype=np.float32), np.asarray(stroke[a:b]))
