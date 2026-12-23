// Typeset LaTeX labels with MathJax (SVG output) and emit one bounding box per visible token.
//
// Input  (stdin, JSONL):  {"id": "...", "latex": "..."}
// Output (stdout, JSONL): {"id", "latex", "boxes": [{token, xMin, yMin, xMax, yMax}], "unmapped": [...]}
// Coordinates are in MathJax units (1/1000 em), x to the right, y DOWNWARD (as in InkML and
// MathWriting's synthetic-bboxes.jsonl). Boxes are in document order.
//
// Usage: node layout.mjs VOCAB.json < labels.jsonl > boxes.jsonl
//   VOCAB.json: JSON list of tokens (e.g. a training vocab.json); used to learn which glyph
//   (Unicode code point) MathJax draws for which token.
// Design decision B14.
import fs from "node:fs";
import readline from "node:readline";
import { mathjax } from "mathjax-full/js/mathjax.js";
import { TeX } from "mathjax-full/js/input/tex.js";
import { SVG } from "mathjax-full/js/output/svg.js";
import { liteAdaptor } from "mathjax-full/js/adaptors/liteAdaptor.js";
import { RegisterHTMLHandler } from "mathjax-full/js/handlers/html.js";
import { AllPackages } from "mathjax-full/js/input/tex/AllPackages.js";

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const doc = mathjax.document("", {
  InputJax: new TeX({ packages: AllPackages }),
  OutputJax: new SVG({ fontCache: "none" }),
});

// --- geometry -------------------------------------------------------------------------
const mul = (a, b) => [ // 2x3 affine matrices [a b c d e f]
  a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],
  a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
  a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5],
];
const I = [1, 0, 0, 1, 0, 0];
function parseTransform(s) {
  let m = I;
  if (!s) return m;
  for (const [, fn, args] of s.matchAll(/(\w+)\(([^)]*)\)/g)) {
    const v = args.split(/[\s,]+/).filter(Boolean).map(Number);
    if (fn === "translate") m = mul(m, [1, 0, 0, 1, v[0], v[1] || 0]);
    else if (fn === "scale") m = mul(m, [v[0], 0, 0, v.length > 1 ? v[1] : v[0], 0, 0]);
    else if (fn === "matrix") m = mul(m, v);
  }
  return m;
}
const apply = (m, x, y) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];

function pathPoints(d) {
  // Absolute and relative M L H V C S Q T Z; control points are included (bbox is approximate).
  const toks = d.match(/[a-zA-Z]|-?\d*\.?\d+(?:e-?\d+)?/g) || [];
  const pts = [];
  let i = 0, cmd = "M", x = 0, y = 0, sx = 0, sy = 0;
  const num = () => Number(toks[i++]);
  const arity = { M: 2, L: 2, T: 2, H: 1, V: 1, C: 6, S: 4, Q: 4, A: 7, Z: 0 };
  while (i < toks.length) {
    if (/[a-zA-Z]/.test(toks[i])) { cmd = toks[i++]; if (cmd.toUpperCase() === "Z") { x = sx; y = sy; continue; } }
    const C = cmd.toUpperCase(), rel = cmd !== C, n = arity[C];
    if (!n) continue;
    const v = []; for (let k = 0; k < n; k++) v.push(num());
    if (C === "H") { x = rel ? x + v[0] : v[0]; pts.push([x, y]); }
    else if (C === "V") { y = rel ? y + v[0] : v[0]; pts.push([x, y]); }
    else if (C === "A") { x = rel ? x + v[5] : v[5]; y = rel ? y + v[6] : v[6]; pts.push([x, y]); }
    else {
      for (let k = 0; k < n; k += 2) pts.push(rel ? [x + v[k], y + v[k + 1]] : [v[k], v[k + 1]]);
      const last = pts[pts.length - 1]; x = last[0]; y = last[1];
    }
    if (C === "M") { sx = x; sy = y; cmd = rel ? "l" : "L"; }
  }
  return pts;
}
function bbox(points) {
  let a = Infinity, b = Infinity, c = -Infinity, e = -Infinity;
  for (const [x, y] of points) { a = Math.min(a, x); b = Math.min(b, y); c = Math.max(c, x); e = Math.max(e, y); }
  return [a, b, c, e];
}
const union = (p, q) => [Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.max(p[2], q[2]), Math.max(p[3], q[3])];

// --- tree walk --------------------------------------------------------------------------
// Returns items {char|rect, box, mml (innermost mml node kind), chain (mml ancestors), moId}
function collect(node, m, chain, out, ctx) {
  const kind = adaptor.kind(node);
  if (kind === "#text" || kind === "#comment") return;
  let mm = m;
  if (kind === "svg" && ctx.depth > 0) {
    // Nested <svg x y width height viewBox>: maps the viewBox onto (x, y, width, height).
    const num = (k) => Number(adaptor.getAttribute(node, k) || 0);
    const vb = (adaptor.getAttribute(node, "viewBox") || "").split(/[\s,]+/).map(Number);
    mm = mul(m, [1, 0, 0, 1, num("x"), num("y")]);
    if (vb.length === 4 && vb[2] && vb[3]) {
      mm = mul(mm, [num("width") / vb[2], 0, 0, num("height") / vb[3], 0, 0]);
      mm = mul(mm, [1, 0, 0, 1, -vb[0], -vb[1]]);
    }
  }
  if (kind === "svg") ctx.depth++;
  if (kind === "g" || kind === "path") mm = mul(mm, parseTransform(adaptor.getAttribute(node, "transform")));
  const mml = adaptor.getAttribute(node, "data-mml-node");
  let ch = chain;
  if (mml) { ch = chain.concat([mml]); if (mml === "mo") ctx.mo++; }
  const moId = mml === "mo" ? ctx.mo : (ch.at(-1) === "mo" ? ctx.lastMo : -1);
  if (mml === "mo") ctx.lastMo = ctx.mo;
  if (kind === "path") {
    const pts = pathPoints(adaptor.getAttribute(node, "d") || "").map(([x, y]) => apply(mm, x, y));
    if (pts.length) out.push({ char: adaptor.getAttribute(node, "data-c"), box: bbox(pts), chain: ch, moId });
  } else if (kind === "rect") {
    const [x, y, w, h] = ["x", "y", "width", "height"].map((k) => Number(adaptor.getAttribute(node, k) || 0));
    const pts = [[x, y], [x + w, y + h]].map(([px, py]) => apply(mm, px, py));
    out.push({ rect: true, box: bbox(pts), chain: ch, moId: -1 });
  }
  for (const c of adaptor.childNodes(node)) collect(c, mm, ch, out, ctx);
}
function render(tex) {
  const node = doc.convert(tex, { display: true });
  const svg = adaptor.childNodes(node).find((c) => adaptor.kind(c) === "svg");
  const out = [];
  collect(svg, I, [], out, { mo: 0, lastMo: -1, depth: 0 });
  const err = out.length === 0 || adaptor.outerHTML(node).includes("data-mjx-error");
  return { items: out, error: err };
}

// --- learn glyph -> token from the vocabulary -------------------------------------------
const vocab = JSON.parse(fs.readFileSync(process.argv[2], "utf-8"));
const SKIP = new Set(["{", "}", "^", "_", " ", "&", "\\\\", "\\begin{matrix}", "\\end{matrix}",
  "<blank>", "<pad>", "<bos>", "<eos>", "<unk>", "\\mathbb", "\\not", "\\frac", "\\sqrt"]);
const ACCENTS = ["\\hat", "\\tilde", "\\vec", "\\dot", "\\overline", "\\underline"];
const charToken = new Map();
for (const t of vocab) {
  if (SKIP.has(t) || ACCENTS.includes(t)) continue;
  const tex = t === "#" ? "\\#" : t === "%" ? "\\%" : t;
  const { items, error } = render(tex);
  const paths = items.filter((it) => it.char);
  if (error || paths.length !== 1) continue;
  if (!charToken.has(paths[0].char)) charToken.set(paths[0].char, t);
}
const baseChar = render("a").items[0].char;
for (const acc of ACCENTS) {
  for (const it of render(`${acc}{a}`).items) if (it.char && it.char !== baseChar) charToken.set(it.char, acc);
}
const radical = render("\\sqrt{a}").items.find((it) => it.char && it.char !== baseChar);
if (radical) charToken.set(radical.char, "\\sqrt");

// --- per label ----------------------------------------------------------------------------
function boxesFor(tex) {
  const { items, error } = render(tex.replace(/^\^/, "{}^"));
  if (error) return { error: true };
  const boxes = [], unmapped = [];
  const moBoxes = new Map(); // stretchy operators drawn in several pieces -> one box
  for (const it of items) {
    const parent = it.chain.at(-1);
    if (it.rect) {
      const outer = [...it.chain].reverse().find((k) => k !== "TeXAtom" && k !== "mrow");
      if (outer === "mfrac") boxes.push({ token: "\\frac", box: it.box });
      else if (outer === "msqrt" || outer === "mroot") {
        const r = [...boxes].reverse().find((b) => b.token === "\\sqrt");
        if (r) r.box = union(r.box, it.box); else boxes.push({ token: "\\sqrt", box: it.box });
      } else if (outer === "mover") boxes.push({ token: "\\overline", box: it.box });
      else if (outer === "munder") boxes.push({ token: "\\underline", box: it.box });
      else unmapped.push("rect:" + outer);
      continue;
    }
    let tok = charToken.get(it.char);
    if (!tok) { unmapped.push(it.char); continue; }
    if (tok === "\\overline" || tok === "\\underline") {  // same glyph; the MathML parent decides
      const acc = [...it.chain].reverse().find((k) => k === "mover" || k === "munder");
      tok = acc === "munder" ? "\\underline" : "\\overline";
    }
    if (parent === "mo" && it.moId >= 0) {
      const prev = moBoxes.get(it.moId);
      if (prev && prev.token === tok) { prev.box = union(prev.box, it.box); continue; }
      const b = { token: tok, box: it.box }; moBoxes.set(it.moId, b); boxes.push(b);
    } else boxes.push({ token: tok, box: it.box });
  }
  return {
    // The root <g transform="scale(1,-1)"> is part of the matrix chain, so y already points down.
    boxes: boxes.map(({ token, box }) => ({ token, xMin: +box[0].toFixed(1), yMin: +box[1].toFixed(1),
                                           xMax: +box[2].toFixed(1), yMax: +box[3].toFixed(1) })),
    unmapped,
  };
}

const rl = readline.createInterface({ input: process.stdin });
for await (const line of rl) {
  if (!line.trim()) continue;
  const { id, latex } = JSON.parse(line);
  let r;
  try { r = boxesFor(latex); } catch (e) { r = { error: String(e.message || e) }; }
  process.stdout.write(JSON.stringify({ id, latex, ...r }) + "\n");
}
