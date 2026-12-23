# Using text recognition (as of 14-11-2026)

Besides mathematics, AsterInk recognizes handwritten text: Latin script (trained on English), Chinese,
French and Arabic. Per language there is an **offline** package (runs in the browser, also without
internet, on a computer about 8 years old) and, where useful, a larger **online** package.

## Packages

Built with `training/scripts/make_text_release.py` in `runs/release/text/` (not in git: the weights are
large and most are non-commercial). Each package: `model*.onnx`, `alphabet.json`, `charlm.json.gz` and
`manifest.json`.

| Package | Type | Download | Character error rate (test) | License |
|---|---|---|---|---|
| `latin-open-offline` | ink | 32 MB | UNIPEN 7.8%, PluColl 0.5% | **open** (UNIPEN terms: logo in the documentation) |
| `latin-nc-offline` | ink | 32 MB | UNIPEN 6.6%, BRUSH 1.2% | nc |
| `latin-nc-online` | ink, 2 models | 74 MB | UNIPEN 6.0% | nc |
| `chinese-offline` | ink | 34 MB | ICDAR 2013 6.8% | nc (CASIA: academic only) |
| `french-offline` | line image | 35 MB | RIMES 3.3% | nc |
| `french-online` | line image, 2 models | 93 MB | RIMES 3.2% | nc |
| `arabic-offline` | line image | 36 MB | KITAB OnlineKhatt 5.0%, KHATT 13.3% | nc |
| `arabic-online` | line image, 2 models | 103 MB | KITAB OnlineKhatt 4.4%, Muharaf 11.7% | nc |

"nc" means: non-commercial use only, as the training data requires (see the `license` field in
`manifest.json`).

## In code

```ts
import * as ort from "onnxruntime-web";
import { CharLm, createTextRecognizer } from "asterink";

const base = "/models/arabic-offline/";
const m = await (await fetch(base + "manifest.json")).json();
ort.env.wasm.numThreads = navigator.hardwareConcurrency >= 4 ? 4 : 1; // 4 threads: ~2x faster
const [session, ...members] = await Promise.all(m.models.map((f: string) => ort.InferenceSession.create(base + f)));
const itos = await (await fetch(base + m.alphabet)).json();
const lmJson = await new Response((await fetch(base + m.lm)).body!.pipeThrough(new DecompressionStream("gzip"))).json();
const recognizer = createTextRecognizer({
  kind: m.kind, rtl: m.rtl, step: m.step ?? undefined, alpha: m.alpha, beta: m.beta,
  session, members, itos, lm: new CharLm(lmJson),
  tensor: (type, data, dims) => new ort.Tensor(type, data, [...dims]),
});
const { text } = await recognizer.recognize(strokes); // strokes: AsterInk Stroke[] of one line
```

Offline: cache the package files locally. Online: load the online package when connected and fall back
to the offline one.

## Speed (measured, onnxruntime-web WASM)

| Package | 1 thread | 4 threads |
|---|---|---|
| Latin (ink), per word | ~0.1 s | |
| Arabic (line image, 616 px), per line incl. language model | 0.41 s | ~0.25 s |

On a computer about 8 years old this is an estimated 1.5–2.5× slower: within ~1 s per line.

## Limitations

- **One line at a time.** Text of several lines has to be split into lines first.
- **Arabic and French are trained on images** (scans and drawn ink), not on live pen ink. A test with
  traced test images gave 12.3% errors (Arabic, with language model). That is an upper bound because of
  the tracing itself; real Arabic pen ink has to show the real quality.
- **Trained on English:** the Latin model knows only ASCII characters. Accents (é, ü, ç) and Dutch,
  Spanish, Turkish and Malay need separately collected ink.
- **Chinese:** training has been stable since 14-11 (fp32, stricter gradient clipping); longer training
  may still improve it.
