"""Profile the raw AsterInk datasets (HWRT, Detexify, UJI v1/v2). Read-only; writes a JSON report.

Usage: python -I analysis/data-sources/profile_sources.py [RAW_DIR] [OUT_JSON]
Defaults: data/raw and analysis/data-sources/profile.json (relative to the repository root).
Standard library only. Takes a few minutes; reads about 2.5 GB.
"""
import csv, gzip, json, re, sys, hashlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "data" / "raw"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "profile.json"
csv.field_size_limit(10**9)
rep = {}

def q(vals):
    vals = sorted(vals)
    if not vals:
        return None
    pick = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
    return {"min": vals[0], "p50": pick(.5), "p95": pick(.95), "p99": pick(.99), "max": vals[-1]}

def stroke_key(strokes):
    """Shape fingerprint: rounded coords only (timing/offset ignored) -> detects copies across sources."""
    pts = [(p[0], p[1]) for s in strokes for p in s]
    if not pts:
        return None
    x0 = min(p[0] for p in pts); y0 = min(p[1] for p in pts)
    norm = tuple(tuple((round(p[0] - x0), round(p[1] - y0)) for p in s) for s in strokes)
    return hashlib.md5(repr(norm).encode()).hexdigest()

def profile(strokes, acc):
    acc["n_strokes"].append(len(strokes))
    npts = sum(len(s) for s in strokes)
    acc["n_points"].append(npts)
    if npts == 0:
        acc["empty"] += 1
        return
    xs = [p[0] for s in strokes for p in s]; ys = [p[1] for s in strokes for p in s]
    acc["width"].append(max(xs) - min(xs)); acc["height"].append(max(ys) - min(ys))
    if len(strokes[0][0]) > 2:
        ts = [p[2] for s in strokes for p in s]
        acc["duration_ms"].append(max(ts) - min(ts))
        if any(b < a for a, b in zip(ts, ts[1:])):
            acc["time_not_monotonic"] += 1
    acc["single_point_strokes"] += sum(1 for s in strokes if len(s) == 1)

def new_acc():
    return {k: [] for k in ("n_strokes", "n_points", "width", "height", "duration_ms")} | \
           {"empty": 0, "time_not_monotonic": 0, "single_point_strokes": 0}

def finish(acc):
    return {k: (q(v) if isinstance(v, list) else v) for k, v in acc.items()}

# ---------- HWRT ----------
hw = RAW / "hwrt"
syms = {}
with open(hw / "symbols.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter=";", quotechar="'"):
        syms[r["symbol_id"]] = r["latex"]
hwrt_keys = {}
hwrt_rep = {"symbols": len(syms)}
for split in ("train", "test"):
    acc = new_acc(); per_sym = Counter(); users = Counter(); ua = Counter(); bad = 0; n = 0
    with open(hw / f"{split}-data.csv", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter=";", quotechar="'")
        header = next(rd)
        for row in rd:
            n += 1
            try:
                sid, uid, data, agent = row
                strokes = [[(p["x"], p["y"], p["time"]) for p in s] for s in json.loads(data)]
            except Exception:
                bad += 1; continue
            per_sym[syms.get(sid, "?" + sid)] += 1; users[uid] += 1; ua[agent] += 1
            profile(strokes, acc)
            k = stroke_key(strokes)
            if k: hwrt_keys[k] = hwrt_keys.get(k, 0) + 1
    fam = Counter()
    for a, c in ua.items():
        al = a.lower()
        dev = "ipad/iphone" if ("ipad" in al or "iphone" in al) else "android" if "android" in al else \
              "windows" if "windows" in al else "mac" if "macintosh" in al else "linux" if "linux" in al else \
              "empty" if not a.strip() else "overig"
        fam[dev] += c
    hwrt_rep[split] = {"header": header, "rows": n, "unparseable": bad, "users": len(users),
                       "top_user_share": round(users.most_common(1)[0][1] / max(1, n - bad), 4),
                       "samples_per_user": q(list(users.values())),
                       "distinct_user_agents": len(ua), "device_family": dict(fam.most_common()),
                       "samples_per_symbol": q(list(per_sym.values())),
                       "top_symbols": per_sym.most_common(8), "geometry": finish(acc)}
    if split == "train": hwrt_users_train = set(users)
    else: hwrt_rep["users_in_both_splits"] = len(hwrt_users_train & set(users))
hwrt_rep["exact_duplicate_shapes_within_hwrt"] = sum(c - 1 for c in hwrt_keys.values() if c > 1)
rep["hwrt"] = hwrt_rep

# ---------- Detexify ----------
dx = RAW / "detexify"
dsyms = {s["id"]: s for s in json.load(open(dx / "symbols.json", encoding="utf-8"))}
acc = new_acc(); per_key = Counter(); n = bad = 0; overlap = 0; dx_keys = Counter()
copy = False
with gzip.open(dx / "detexify.sql.gz", "rt", encoding="utf-8") as f:
    for line in f:
        if line.startswith("COPY samples"):
            copy = True; cols = line; continue
        if copy:
            if line.startswith("\\."):
                copy = False; continue
            n += 1
            try:
                _id, key, strokes = line.rstrip("\n").split("\t")
                strokes = json.loads(strokes.replace("\\\\", "\\"))
            except Exception:
                bad += 1; continue
            per_key[key] += 1
            strokes = [[tuple(p) for p in s] for s in strokes if s]
            profile(strokes, acc)
            k = stroke_key(strokes)
            if k:
                dx_keys[k] += 1
                if k in hwrt_keys: overlap += 1
mm = Counter("math" if dsyms.get(k, {}).get("mathmode") else "text" for k in per_key.elements())
rep["detexify"] = {"copy_header": cols.strip(), "rows": n, "unparseable": bad,
                   "symbols_in_json": len(dsyms), "symbols_with_samples": len(per_key),
                   "keys_not_in_json": sum(1 for k in per_key if k not in dsyms),
                   "packages": Counter(k.split("-")[0] for k in per_key).most_common(10),
                   "mode_split": dict(mm),
                   "samples_per_symbol": q(list(per_key.values())),
                   "top_symbols": [(dsyms.get(k, {}).get("command", k), c) for k, c in per_key.most_common(8)],
                   "geometry": finish(acc),
                   "exact_duplicate_shapes_within_detexify": sum(c - 1 for c in dx_keys.values() if c > 1),
                   "samples_identical_to_an_hwrt_sample": overlap}

# ---------- UJI v2 ----------
txt = (RAW / "uji-pen-v2" / "ujipenchars2.txt").read_text(encoding="latin-1")
acc = new_acc(); per_char = Counter(); writers = Counter(); sets = Counter()
for m in re.finditer(r"^WORD (\S+) (\S+)\n((?:  .*\n?)+)", txt, re.M):
    ch, wid, body = m.groups()
    strokes = []
    for pl in re.findall(r"POINTS \d+ # ([\d ]+)", body):
        v = list(map(int, pl.split())); strokes.append(list(zip(v[0::2], v[1::2])))
    per_char[ch] += 1; w = wid.rsplit("-", 1)[0]; writers[w] += 1; sets[w.split("_")[0]] += 1
    profile(strokes, acc)
rep["uji_v2"] = {"samples": sum(per_char.values()), "classes": len(per_char), "writers": len(writers),
                 "split": dict(sets), "samples_per_class": q(list(per_char.values())),
                 "geometry_units_0.01mm": finish(acc)}

# ---------- UJI v1 ----------
acc = new_acc(); n1 = 0; dt = Counter()
for fp in sorted((RAW / "uji-pen-v1").glob("UJIpenchars-w*")):
    t = fp.read_text(encoding="latin-1")
    dt.update(re.findall(r"^\.DT (\S+)", t, re.M))
    for seg in re.split(r"^\.SEGMENT ", t, flags=re.M)[1:]:
        n1 += 1
        strokes = [[tuple(map(int, l.split())) for l in blk.strip().splitlines() if l.strip()]
                   for blk in re.findall(r"\.PEN_DOWN\n(.*?)\.PEN_UP", seg, re.S)]
        profile(strokes, acc)
rep["uji_v1"] = {"segments": n1, "files": 11, "dt_values": dict(dt), "geometry": finish(acc)}

OUT.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
print("ok")
