"""CASIA online Chinese handwriting (OLHWDB) into the sharded cache (nc track, 2026-11-14).

Inputs: the zips as downloaded from https://nlpr.ia.ac.cn/databases/handwriting/Download.html
(kept unchanged in data/raw/casia-online). Licence: free for academic research, commercial use
subject to a paid licence, copyright with CASIA -> nc reference model only.

Splits written to <out>/casia/:
- train / valid: text lines of OLHWDB2.0-2.2 Train (WPTT); 20 writers held out as valid.
- test2x: OLHWDB2.0-2.2 Test (WPTT).
- test13: the ICDAR 2013 competition set (60 other writers, 3,432 lines, 91,576 characters).
- synth: new lines composed from the isolated characters (OLHWDB1.0-1.2 Train, POT) of ONE
  writer at a time, with text cut from the train lines (65%) or random characters of that writer
  (35%, so all ~7,000 classes occur) (Chinese characters stand apart, so this
  does not break joins the way it did for English, report 2026-11-13).
Unreadable characters (tag 0xffff) are removed from test labels and make a train line unusable.
The data has no time channel: synthetic time at the median MathWriting pen speed, like CROHME.
Points are resampled at 0.4 letter heights (about 23 points per character; 0.15 gives 1,500).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.cache import write_shard  # noqa: E402
from asterink_ml.casia import read_pot, read_wptt  # noqa: E402
from asterink_ml.preprocess import letter_height, normalize  # noqa: E402

STEP = 0.4
MAX_POINTS = 1600
MS_PER_UNIT, MS_GAP = 14.0 / 0.15, 230.0  # MathWriting medians (per letter height, between strokes)
PUNCT_LOW = set("，。、．,.")


def timed(strokes):
    """(n,2) int strokes -> (n,3) float x, y, t with synthetic time."""
    st = [np.asarray(s, np.float64) for s in strokes if len(s)]
    if not st:
        return []
    h = letter_height([np.column_stack([s, np.zeros(len(s))]) for s in st])
    out, t0 = [], 0.0
    for s in st:
        d = np.concatenate([[0.0], np.linalg.norm(np.diff(s, axis=0), axis=1)]) / h
        t = t0 + np.cumsum(d) * MS_PER_UNIT
        out.append(np.column_stack([s, t]))
        t0 = t[-1] + MS_GAP
    return out


def writer_of(name: str) -> str:
    m = re.search(r"(\d+)", Path(name).stem)
    return str(int(m.group(1))) if m else Path(name).stem


def wptt_job(args):
    zpath, member, test = args
    data = zipfile.ZipFile(zpath).read(member)
    out, skipped = [], {}
    for k, (chars, strokes) in enumerate(read_wptt(data)):
        if None in chars and not test:
            skipped["unreadable"] = skipped.get("unreadable", 0) + 1
            continue
        label = "".join(c for c in chars if c)
        st = timed(strokes)
        if not label or not st:
            skipped["empty"] = skipped.get("empty", 0) + 1
            continue
        feats, sid = normalize(st, STEP)
        if len(feats) > MAX_POINTS and not test:
            skipped["long"] = skipped.get("long", 0) + 1
            continue
        out.append(({"id": f"casia-{Path(member).stem}-{k}", "label": label, "writer": writer_of(member),
                     "unreadable": chars.count(None)}, feats, sid))
    return out, skipped


def pot_alphabet(args):
    zpath, member = args
    alpha: dict[str, list] = {}
    for lab, strokes, _ in read_pot(zipfile.ZipFile(zpath).read(member)):
        if lab and strokes:
            alpha.setdefault(lab, []).append([np.asarray(s, np.float64) for s in strokes])
    return writer_of(member), alpha


WRITERS: list = []
TEXTS: list = []
KEYS: list = []
RANDOM_SHARE = 0.35  # lines of random characters: the train texts hold only 2,655 classes, the
# isolated characters ~7,000 (ICDAR 2013 uses 7,356), so text alone would leave most classes unseen


def _init(writers, texts):
    global WRITERS, TEXTS, KEYS
    WRITERS, TEXTS = writers, texts
    KEYS = [sorted(a) for _, a in writers]


def compose(args):
    k, seed = args
    rng = random.Random(seed)
    w = rng.randrange(len(WRITERS))
    writer, alpha = WRITERS[w]
    if rng.random() < RANDOM_SHARE:
        text = "".join(rng.choice(KEYS[w]) for _ in range(rng.randint(8, 28)))
        return _render(k, rng, writer, alpha, text)
    for _ in range(30):
        src = TEXTS[rng.randrange(len(TEXTS))]
        n = rng.randint(8, 28)
        i = rng.randrange(max(len(src) - n, 0) + 1)
        text = src[i:i + n]
        if text and all(c in alpha for c in text):
            break
    else:
        return None
    return _render(k, rng, writer, alpha, text)


def _render(k, rng, writer, alpha, text):
    sizes = [max(np.ptp(np.concatenate(alpha[c][0])[:, 1]), np.ptp(np.concatenate(alpha[c][0])[:, 0]))
             for c in text if c not in PUNCT_LOW]
    H = float(np.median(sizes)) if sizes else 40.0
    x, strokes = 0.0, []
    for c in text:
        inst = rng.choice(alpha[c])
        p = np.concatenate(inst)
        x0, x1, y0, y1 = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
        dy = (H - (y1 - y0)) - y0 if c in PUNCT_LOW else (H - (y1 - y0)) / 2 - y0
        dy += rng.gauss(0, 0.04 * H)
        for s in inst:
            strokes.append(s + np.array([x - x0, dy]))
        x += (x1 - x0) + H * rng.uniform(0.05, 0.25)
    st = timed(strokes)
    feats, sid = normalize(st, STEP)
    if len(feats) > MAX_POINTS:
        return None
    return {"id": f"casia-synth-{k}", "label": text, "writer": writer}, feats, sid


def members(zpaths, ext):
    return [(str(z), m) for z in zpaths for m in sorted(zipfile.ZipFile(z).namelist()) if m.lower().endswith(ext)]


def write(out: Path, items):
    for k in range(0, max(len(items), 1), 20000):
        write_shard(out, k // 20000, items[k:k + 20000])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="data/raw/casia-online")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synth", type=int, default=200000)
    ap.add_argument("--valid-writers", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--synth-text", default="", help="text lines for the synthetic lines instead of the train "
                    "labels (the train texts repeat across writers and get learned by heart, 2026-11-14)")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out) / "casia"
    info: dict = {"license": "CASIA OLHWDB: academic research only, commercial use paid; nc track", "skipped": {}}

    def run(jobs):
        items = []
        with ProcessPoolExecutor(a.workers) as ex:
            for res, sk in ex.map(wptt_job, jobs, chunksize=4):
                items += res
                for k, v in sk.items():
                    info["skipped"][k] = info["skipped"].get(k, 0) + v
        return items

    train = run([(z, m, False) for z, m in members(sorted(raw.glob("WPTT2.*-Train.zip")), ".wptt")])
    writers = sorted({m["writer"] for m, _, _ in train})
    random.Random(2026).shuffle(writers)
    held = set(writers[: a.valid_writers])
    split = {"train": [t for t in train if t[0]["writer"] not in held],
             "valid": [t for t in train if t[0]["writer"] in held],
             "test2x": run([(z, m, True) for z, m in members(sorted(raw.glob("WPTT2.*-Test.zip")), ".wptt")]),
             "test13": run([(z, m, True) for z, m in members([raw / "Competition13wptt.zip"], ".wptt")])}
    train_text = {m["label"] for m, _, _ in split["train"]}
    for name in ("valid", "test2x", "test13"):
        for m, _, _ in split[name]:
            m["seen_text"] = m["label"] in train_text
    texts = [m["label"] for m, _, _ in split["train"]]
    if a.synth_text:
        texts = [t for t in Path(a.synth_text).read_text(encoding="utf-8").splitlines() if len(t) >= 8]
        info["synth_text"] = {"file": a.synth_text, "lines": len(texts)}

    if a.synth:
        jobs = [j for j in members(sorted(raw.glob("Pot1.*Train.zip")), ".pot") if writer_of(j[1]) not in held]
        with ProcessPoolExecutor(a.workers) as ex:
            alphabets = [w for w in ex.map(pot_alphabet, jobs) if w[1]]
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(alphabets, texts)) as ex:
            split["synth"] = [r for r in ex.map(compose, [(k, 1000 + k) for k in range(a.synth)], chunksize=256) if r]
        info["pot_writers"] = len(alphabets)
    for name, items in split.items():
        write(out / name, items)
    info["samples"] = {k: len(v) for k, v in split.items()}
    info["chars"] = {k: sum(len(m["label"]) for m, _, _ in v) for k, v in split.items()}
    info["writers"] = {k: len({m["writer"] for m, _, _ in v}) for k, v in split.items()}
    info["valid_writers"] = sorted(held)
    info["classes"] = len({c for v in split.values() for m, _, _ in v for c in m["label"]})
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
