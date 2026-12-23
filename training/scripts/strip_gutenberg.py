"""Join Project Gutenberg books into one text file without their licence header and footer.

    python training/scripts/strip_gutenberg.py DIR OUT
Every DIR/*.txt (except OUT) is cut to the part between "*** START OF" and "*** END OF"; books are
separated by blank lines. The books used are in the public domain in the USA (Gutenberg's terms).
"""
import re
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
out = []
for f in sorted(src.glob("*.txt")):
    if f.resolve() == dst.resolve():
        continue
    t = f.read_text(encoding="utf-8", errors="ignore").replace("\r", "")
    a, b = t.find("*** START OF"), t.find("*** END OF")
    if a >= 0 and b > a:
        t = t[t.find("\n", a) + 1: b]
    out.append(t)
dst.write_text("\n\n".join(out), encoding="utf-8")
print(len(out), "books,", sum(map(len, out)), "chars")
