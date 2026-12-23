"""Write the ids of a cache split whose meta field matches, one per line.

    python training/scripts/split_ids.py data/cache/unipen/valid cat 6,7,8 OUT
    python training/scripts/split_ids.py data/cache/casia2/valid seen_text false OUT
"""
import json
import sys
from pathlib import Path

d, field, values, out = sys.argv[1:5]
want = {v.strip().lower() for v in values.split(",")}
ids = [m["id"] for f in sorted(Path(d).glob("*.meta.jsonl")) for m in map(json.loads, open(f, encoding="utf-8"))
       if str(m.get(field)).lower() in want]
Path(out).write_text("\n".join(ids), encoding="utf-8")
print(len(ids), "ids")
