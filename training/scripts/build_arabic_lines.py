"""Build the Arabic line-image cache (nc reference experiment; see asterink_ml/arabic.py).

Sources (all non-commercial research use at best; nc track only):
- KHATT (KFUPM), the user's copy in data/raw/KHATT-Arabic/archive.zip: 9,522 + 1,905 deskewed line
  scans with labels as letter codes (`ke,la,sp,...`). The code table below was derived by aligning
  598 lines that also exist with Unicode ground truth in benhachem/KHATT (Hugging Face); `teE`
  is the teh marbuta (فائدة, الخيمة), `dot` and `scr` are absent from the Unicode ground truth.
- OnlineKhatt (gagan3012/OnlineKhatt, Hugging Face): 8,498 rendered pen-ink lines, Unicode text.
- Muharaf public part (aamijar/muharaf-public, CC BY-NC-SA 4.0): 22,092 / 1,069 / 1,334 lines of
  historical manuscripts (19th-21st century), optional (added 2026-11-14).
- KITAB-Bench test sets (ahmedheakl/arocrbench_{onlinekhatt,khatt,adab,muharaf}): 200 lines each,
  evaluation only. Every training line whose normalised text equals a KITAB line is removed.
Usage (on the pod):
    python training/scripts/build_arabic_lines.py --root /root/ar --out data/cache/arabic
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from asterink_ml.arabic import clean_text, kitab_normalize, prepare_image  # noqa: E402

CODES = dict(sp=" ", aa="ا", la="ل", ya="ي", ma="م", na="ن", wa="و", ra="ر", ba="ب", ta="ت", he="ه", fa="ف", ay="ع",
             ha="ح", da="د", ke="ك", se="س", ja="ج", ka="ق", tee="ة", teE="ة", ae="أ", sa="ص", to="ط", kh="خ", gh="غ",
             sh="ش", th="ث", de="ض", zha="ظ", dh="ذ", za="ز", ee="ى", al="ئ", laaa="لا", ah="إ", wl="ؤ", hh="ء",
             laae="لأ", laah="لإ", laam="لآ", am="آ", com="،", col=":", dbq='"', brc=")", bro="(", hyp="-", exc="!",
             fsl="/", equ="=", dot="", scr="", **{f"n{i}": str(i) for i in range(10)})


def text_of_codes(seq: list[str]) -> str | None:
    if any(c not in CODES for c in seq):
        return None
    s = "".join(CODES[c] for c in seq)
    return re.sub(r" +([،:)!])", r"\1", s)


def load_khatt(root: Path):
    out = []
    for csv_name, img_dir, split in [("Train.csv", "Train_deskewed/Train_deskewed", "khatt_train"),
                                     ("Validation.csv", "Validate_deskewed/Validate_deskewed", "khatt_val")]:
        for row in csv.reader(open(root / "khatt" / csv_name, encoding="utf-8")):
            if not row or not row[0].endswith((".tif", ".jpg")):
                continue
            seq = []
            for t in row[1:]:
                if t in ("", ";"):
                    break
                seq.append(t)
            text = text_of_codes(seq)
            stem = row[0][:-4]
            img = root / "khatt" / img_dir / (stem + ".jpg")
            if text and img.exists():
                out.append((split, "khatt-" + stem, str(img), None, text, True))
    return out


def load_parquet(path: Path, split: str, prefix: str, binarize: bool = False):
    import pyarrow.parquet as pq
    t = pq.read_table(path).to_pylist()
    return [(split, f"{prefix}-{i}", None, r["image"]["bytes"], r["text"], binarize) for i, r in enumerate(t)]


ROBUST = False


def process(item):
    split, sid, path, data, text, binarize = item
    from PIL import Image
    im = Image.open(path if path else io.BytesIO(data)).convert("L")
    arr = prepare_image(np.asarray(im), binarize, ROBUST)
    text = clean_text(text or "")
    if arr is None or not text:
        return None
    return split, sid, arr, text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--robust-crop", action="store_true", help="see arabic.prepare_image")
    a = ap.parse_args()
    global ROBUST
    ROBUST = a.robust_crop
    root = Path(a.root)
    items = load_khatt(root)
    ok = root / "gagan3012_OnlineKhatt" / "data"
    for s in ("train", "dev", "test"):
        items += load_parquet(next(ok.glob(f"{s}-*.parquet")), f"okhatt_{s}", f"okhatt-{s}")
    for name in ("onlinekhatt", "khatt", "adab", "muharaf"):
        d = root / f"ahmedheakl_arocrbench_{name}" / "data"
        if d.exists():  # KHATT and Muharaf are scans; OnlineKhatt and ADAB are rendered pen ink
            items += load_parquet(next(d.glob("train-*.parquet")), f"kitab_{name}", f"kitab-{name}",
                                  binarize=name in ("khatt", "muharaf"))
    mu = root / "aamijar_muharaf-public" / "data"  # Muharaf public part, CC BY-NC-SA 4.0 (2026-11-14)
    if mu.exists():
        for s, split in (("train", "muharaf_train"), ("validation", "muharaf_val"), ("test", "muharaf_test")):
            for f in sorted(mu.glob(f"{s}-*.parquet")):
                items += load_parquet(f, split, f"muharaf-{s}-{f.stem[-14:-9]}", binarize=True)
    with ProcessPoolExecutor(a.workers) as ex:
        res = [r for r in ex.map(process, items, chunksize=32) if r is not None]
    splits: dict[str, list] = {}
    for split, sid, arr, text in res:
        splits.setdefault(split, []).append((sid, arr, text))
    kitab = {kitab_normalize(t) for s in splits if s.startswith("kitab_") for _, _, t in splits[s]}
    removed = {}
    for s in ("khatt_train", "okhatt_train", "khatt_val", "okhatt_dev", "muharaf_train", "muharaf_val"):
        if s not in splits:
            continue
        before = len(splits[s])
        splits[s] = [x for x in splits[s] if kitab_normalize(x[2]) not in kitab]
        removed[s] = before - len(splits[s])
    train_text = {kitab_normalize(t) for s in ("khatt_train", "okhatt_train", "muharaf_train") for _, _, t in splits.get(s, [])}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = {"items": len(items), "kept": len(res), "removed_kitab_overlap": removed, "splits": {}}
    for s, xs in splits.items():
        widths = np.array([x[1].shape[1] for x in xs])
        np.savez(out / f"{s}.npz", imgs=np.concatenate([x[1] for x in xs], axis=1),
                 offsets=np.concatenate([[0], np.cumsum(widths)]))
        meta = [{"id": sid, "text": t, "seen_text": kitab_normalize(t) in train_text} for sid, _, t in xs]
        (out / f"{s}.meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        info["splits"][s] = {"n": len(xs), "seen_text": sum(m["seen_text"] for m in meta),
                             "median_width": int(np.median(widths))}
    info["chars"] = "".join(sorted({c for xs in splits.values() for _, _, t in xs for c in t}))
    info["license"] = ("KHATT / Online-KHATT (KFUPM): research use; Muharaf public: CC BY-NC-SA 4.0; "
                       "KITAB-Bench test sets (evaluation only); nc track only")
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
