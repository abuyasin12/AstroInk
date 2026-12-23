"""Assemble the recognition packages (offline and online tier per script: languages and mathematics).

    python training/scripts/make_text_release.py --src runs/pod/text --math-src runs/pod --out runs/release/text
Every package directory holds the model file(s), the alphabet, the character LM (gzip JSON) and
manifest.json with what createTextRecognizer needs (kind, rtl, step, alpha, beta) plus the
measured accuracy and the licence track. Model weights are not committed (runs/ is ignored):
the nc packages may only be used non-commercially (see each manifest).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

O = "runs/opt"
OPEN_LATIN = ("open: UNIPEN (training of commercial recognizers allowed; show the UNIPEN logo in the "
              "product documentation; no reference to writer identities) + PluColl (CC BY 4.0, "
              "L. Schomaker, NICI) + LM text from Project Gutenberg (public domain)")
PACKAGES = [
    {"name": "latin-open-offline", "kind": "ink", "rtl": False, "step": 0.15, "alpha": 0.4, "beta": 1.0,
     "models": [f"{O}/latin-open2/onnx-int8/encoder.onnx"], "alphabet": f"{O}/latin-open2/vocab.json",
     "lm": f"{O}/latin-open2/lm/charlm-500000.json.gz", "license": OPEN_LATIN,
     "results": f"{O}/latin-open2-lm/results.json"},
    {"name": "latin-nc-offline", "kind": "ink", "rtl": False, "step": 0.15, "alpha": 0.4, "beta": 2.0,
     "models": [f"{O}/latin-nc/onnx-int8/encoder.onnx"], "alphabet": f"{O}/latin-nc/vocab.json",
     "lm": f"{O}/latin-nc/lm/charlm-500000.json.gz", "license": "nc: BRUSH (non-commercial research) + Wikipedia LM",
     "results": f"{O}/latin-nc-lm/results.json"},
    {"name": "latin-nc-online", "kind": "ink", "rtl": False, "step": 0.15, "alpha": 0.4, "beta": 2.0,
     "models": [f"{O}/latin-nc2/onnx-int8/encoder.onnx", f"{O}/latin-nc/onnx-int8/encoder.onnx"],
     "alphabet": f"{O}/latin-nc/vocab.json", "lm": f"{O}/latin-nc/lm/charlm-4000000.json.gz",
     "license": "nc: BRUSH (non-commercial research) + Wikipedia LM", "results": f"{O}/latin-nc2-lm-online/results.json"},
    {"name": "chinese-offline", "kind": "ink", "rtl": False, "step": 0.4, "alpha": 0.7, "beta": 2.0,
     "models": ["zh-stable/runs/opt/zhA/onnx-int8/encoder.onnx"], "alphabet": "zh-stable/runs/opt/zhA/vocab.json",
     "lm": "zh-stable/runs/opt/zhA/charlm-500000.json.gz",
     "license": "nc: CASIA OLHWDB (academic research only; commercial use needs a paid licence) + Wikipedia LM",
     "results": "zh-stable/runs/opt/lm-zhA/results.json",
     "note": "zhA: stable fp32 run (2026-11-14); also the online tier: an ensemble with the bf16 run was not better"},
    {"name": "french-offline", "kind": "lines", "rtl": False, "alpha": 0.3, "beta": 0.0,
     "models": ["rimes/runs/opt/rimes/onnx/lines.onnx"], "alphabet": "rimes/runs/opt/rimes/onnx/itos.json",
     "lm": "rimes/runs/opt/rimes/onnx/charlm.json.gz", "license": "nc: RIMES (CC BY-NC 4.0) + Wikipedia LM",
     "results": "rimes/runs/opt/lm-rimes/results.json"},
    {"name": "french-online", "kind": "lines", "rtl": False, "alpha": 0.3, "beta": 2.0,
     "models": ["rimes/runs/opt/rimes/onnx/lines.onnx", "rimes/runs/opt/rimes-h384/onnx/lines.onnx"],
     "alphabet": "rimes/runs/opt/rimes/onnx/itos.json", "lm": "rimes/runs/opt/rimes/onnx/charlm.json.gz",
     "license": "nc: RIMES (CC BY-NC 4.0) + Wikipedia LM", "results": "rimes/runs/opt/lm-rimes+rimes-h384/results.json"},
    {"name": "arabic-offline", "kind": "lines", "rtl": True, "alpha": 0.3, "beta": 2.0, "spike_lead": 0.45,
     "models": ["arabic/runs/opt/arabic-mu/onnx/lines.onnx"], "alphabet": "arabic/runs/opt/arabic-mu/onnx/itos.json",
     "lm": "arabic/runs/opt/arabic-mu/onnx/charlm-500000.json.gz",
     "license": "nc: KHATT / Online-KHATT (research use) + Muharaf (CC BY-NC-SA 4.0) + Wikipedia LM",
     "results": "arabic/runs/opt/lm-arabic-mu/results.json"},
    {"name": "arabic-online", "kind": "lines", "rtl": True, "alpha": 0.3, "beta": 2.0, "spike_lead": 0.45,
     "models": ["arabic/runs/opt/arabic-mu/onnx/lines.onnx", "arabic/runs/opt/arabic-mu-h384/onnx/lines.onnx"],
     "alphabet": "arabic/runs/opt/arabic-mu/onnx/itos.json",
     "lm": "arabic/runs/opt/arabic-mu/onnx/charlm-3000000.json.gz",
     "license": "nc: KHATT / Online-KHATT (research use) + Muharaf (CC BY-NC-SA 4.0) + Wikipedia LM",
     "results": "arabic/runs/opt/lm-arabic-mu+arabic-mu-h384/results.json",
     "note": "the 3-model ensemble with the first model (no Muharaf) was slightly better on dev and OnlineKhatt "
             "but worse on historical script, and has another alphabet; not used"},
]


# Mathematics (2026-11-13 report, "K" set-ups): encoder + decoder per model, LaTeX LM for beam
# rescoring. Results are whole formules correct (ExpRate) from the report; the browser-tier
# packages are int8 / fp32 exports of the same checkpoints.
MATH_LICENSE = "nc: MathWriting-2024 (CC BY-NC-SA 4.0) + CROHME (CC BY-NC-SA 3.0)"
MATH_PACKAGES = [
    {"name": "math-offline", "script": "math", "tier": "offline", "mode": "greedy",
     "models": ["opt/cr2/onnx-int8"], "license": MATH_LICENSE,
     "test_results": {"mathwriting_test": {"exprate_fp32": 0.642}, "crohme2019": {"exprate_fp32": 0.756}},
     "note": "K1: one model (cr2), greedy; int8 differs from fp32 on a few near-ties (v/V, u/v)"},
    {"name": "math-online", "script": "math", "tier": "online", "mode": "beam", "beam": 4, "lm_weight": 0.3,
     "len_bonus": 0.3, "models": ["opt/cr1/onnx", "opt/cr2/onnx"], "lm": "lm-web/onnx/lm.onnx", "license": MATH_LICENSE,
     "test_results": {"mathwriting_test": {"exprate": 0.690, "cer": 0.0428}, "crohme2019": {"exprate": 0.812, "cer": 0.0304},
                      "crohme2014": {"exprate": 0.765}, "crohme2016": {"exprate": 0.765}},
     "note": "K3: cr1 + cr2 ensemble, beam 4, LaTeX LM rescoring; 1.9 s per formula in WASM (1 thread)"},
]
SCRIPT_OF = {"latin-open": "latin", "latin-nc": "latin", "chinese": "chinese", "french": "french", "arabic": "arabic"}


def build_math(src: Path, out: Path) -> list[dict]:
    """src: runs/pod (holds opt/cr1, opt/cr2, lm-web)."""
    entries = []
    for p in MATH_PACKAGES:
        d = out / p["name"]
        d.mkdir(parents=True, exist_ok=True)
        models = []
        for i, m in enumerate(p["models"]):
            for part in ("encoder", "decoder"):
                shutil.copy(src / m / f"{part}.onnx", d / f"{part}{i}.onnx")
            models.append({"encoder": f"encoder{i}.onnx", "decoder": f"decoder{i}.onnx"})
        shutil.copy(src / p["models"][0] / "vocab.json", d / "vocab.json")
        if p.get("lm"):
            shutil.copy(src / p["lm"], d / "lm.onnx")
        size = sum(f.stat().st_size for f in d.iterdir() if f.name != "manifest.json")
        manifest = {"name": p["name"], "kind": "math", "script": "math", "tier": p["tier"], "mode": p["mode"],
                    "beam": p.get("beam"), "lm_weight": p.get("lm_weight"), "len_bonus": p.get("len_bonus"),
                    "models": models, "vocab": "vocab.json", "lm": "lm.onnx" if p.get("lm") else None,
                    "license": p["license"], "download_mb": round(size / 1e6, 1), "test_results": p["test_results"],
                    "calibration": None, "note": p["note"]}
        (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(p["name"], manifest["download_mb"], "MB")
        entries.append(manifest)
    return entries


def summary(results: Path) -> dict:
    d = json.loads(results.read_text(encoding="utf-8"))
    lm, base = d.get("lm", {}), d.get("no_lm") or d.get("greedy_like") or {}
    pick = lambda v: v.get("kitab", v)  # noqa: E731 - line-image results nest the metric
    return {s: {"cer": pick(v)["cer"], "wer": pick(v)["wer"], "cer_without_lm": pick(base[s])["cer"]}
            for s, v in lm.items() if s in base}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--math-src", help="runs/pod: also build the math packages")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    index = build_math(Path(a.math_src), out) if a.math_src else []
    for p in PACKAGES:
        d = out / p["name"]
        d.mkdir(parents=True, exist_ok=True)
        models = []
        for i, m in enumerate(p["models"]):
            name = f"model{i}.onnx"
            shutil.copy(src / m, d / name)
            models.append(name)
        shutil.copy(src / p["alphabet"], d / "alphabet.json")
        shutil.copy(src / p["lm"], d / "charlm.json.gz")
        size = sum(f.stat().st_size for f in d.iterdir() if f.name != "manifest.json")
        # spike_lead: where the model fires inside a character, for the ink pieces per character
        # (candidates.ts inkPieces; measured with eval_stroke_alignment.ts, 2026-11-15)
        manifest = {k: p[k] for k in ("name", "kind", "rtl", "alpha", "beta", "spike_lead", "license") if k in p}
        family, tier = p["name"].rsplit("-", 1)
        manifest.update({"script": SCRIPT_OF[family], "tier": tier, "step": p.get("step"), "models": models,
                         "alphabet": "alphabet.json", "lm": "charlm.json.gz",
                         "download_mb": round(size / 1e6, 1), "test_results": summary(src / p["results"]),
                         "calibration": None, "note": p.get("note", "")})
        cal = d / "calibration.json"  # written by calibrate_text.ts
        if cal.exists():
            manifest["calibration"] = json.loads(cal.read_text(encoding="utf-8"))
        (d / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(p["name"], manifest["download_mb"], "MB", json.dumps(manifest["test_results"]))
        index.append(manifest)
    # index.json: what an app or the API offers; the user picks the script, the tier follows the connection
    (out / "index.json").write_text(json.dumps([{k: m[k] for k in ("name", "kind", "script", "tier", "license",
                                                                    "download_mb")} for m in index],
                                               ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
