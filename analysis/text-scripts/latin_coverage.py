"""Coverage of the Latin-script languages by the open handwriting sources we already have.

For each language: which characters are needed, how many open pen samples exist per
character (UJI Pen Characters v2, and the HWRT/Detexify symbol bank), and which characters
have none. Characters without samples must come from composition (base letter + diacritic
stroke) or from our own collection.

Run from the repository root:  python -I analysis/text-scripts/latin_coverage.py
Writes analysis/text-scripts/latin_coverage.json.
"""
from __future__ import annotations

import html
import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UJI = ROOT / "data" / "raw" / "uji-pen-v2" / "ujipenchars2.txt"
BANK = ROOT / "analysis" / "symbols" / "bank_summary.json"
OUT = ROOT / "analysis" / "text-scripts" / "latin_coverage.json"

BASE = string.ascii_lowercase + string.ascii_uppercase
DIGITS = string.digits
PUNCT = ".,;:!?'\"()-"

# Letters beyond a-z/A-Z in everyday writing (uppercase forms are added below).
EXTRA = {
    "en": "",
    "ms": "",
    "id": "",
    "nl": "éëïöüèáóú",          # e.g. één, ideeën, coördinatie, reünie, crème, ná
    "es": "áéíóúüñ",
    "fr": "àâæçéèêëîïôœùûüÿ",
    "tr": "çğıöşü",             # Turkish dotless ı and dotted İ handled below
}
PUNCT_EXTRA = {"es": "¿¡", "fr": "«»"}


def needed(lang: str) -> list[str]:
    letters = set(BASE)
    for ch in EXTRA[lang]:
        letters.add(ch)
        up = ch.upper()
        if len(up) == 1:
            letters.add(up)
    if lang == "tr":
        letters |= {"İ", "ı"}
    return sorted(letters) + list(DIGITS) + list(PUNCT + PUNCT_EXTRA.get(lang, ""))


def uji_counts() -> Counter:
    counts: Counter = Counter()
    label = None
    for line in UJI.read_text(encoding="latin-1").splitlines():
        m = re.match(r"// (?:Non-)?ASCII char: (.+)$", line)
        if m:
            raw = m.group(1).strip()
            label = raw if len(raw) == 1 else html.unescape(f"&{raw};")
        elif line.startswith("WORD") and label:
            counts[label] += 1
    return counts


def bank_counts() -> Counter:
    d = json.loads(BANK.read_text(encoding="utf-8"))
    per = d["per_token"]
    out: Counter = Counter()
    for tok, v in per.items():
        # The bank already contains UJI v2; count only the other sources (HWRT, Detexify).
        n = sum(c for src, c in v.items() if not src.startswith("uji"))
        if len(tok) == 1:
            out[tok] += n
    return out


def base_of(ch: str) -> str:
    if ch == "ı":
        return "ı"
    d = unicodedata.normalize("NFD", ch)
    return d[0]


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    uji, bank = uji_counts(), bank_counts()
    report = {"sources": {"uji_v2_samples": sum(uji.values()), "bank_single_char_samples": sum(bank.values())},
              "languages": {}}
    for lang in EXTRA:
        rows, missing, composable = [], [], []
        for ch in needed(lang):
            n_uji, n_bank = uji.get(ch, 0), bank.get(ch, 0)
            rows.append({"char": ch, "uji": n_uji, "bank": n_bank})
            if n_uji + n_bank == 0:
                b = base_of(ch)
                (composable if b != ch and uji.get(b, 0) + bank.get(b, 0) > 0 else missing).append(ch)
        have = sum(1 for r in rows if r["uji"] + r["bank"] > 0)
        report["languages"][lang] = {
            "needed": len(rows), "with_samples": have,
            "composable_from_base_plus_diacritic": "".join(composable),
            "no_source": "".join(missing),
            "min_samples_letters": min(r["uji"] + r["bank"] for r in rows if r["char"].isalpha() and r["uji"] + r["bank"] > 0),
            "chars": rows,
        }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for lang, r in report["languages"].items():
        print(f"{lang}: {r['with_samples']}/{r['needed']} with samples; compose: {r['composable_from_base_plus_diacritic'] or '-'}; "
              f"none: {r['no_source'] or '-'}; min letter samples: {r['min_samples_letters']}")


if __name__ == "__main__":
    main()
