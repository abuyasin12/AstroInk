import type { Stroke } from "../contract/ink.ts";

/**
 * Draws pen strokes as the line image that the line-image recognizers read
 * (training/asterink_ml/arabic.py, prepare_image): ink = 1 on 0, cropped to the ink with a small
 * margin, 64 px high, at most 2400 px wide, mirrored for right-to-left scripts.
 *
 * The models were trained on scanned lines (KHATT, Muharaf, RIMES) and rendered pen ink
 * (OnlineKhatt). Measured on the 64 px training images (2026-11-14): median stroke thickness
 * 3-4 px (OnlineKhatt 4, KHATT and RIMES 3), ink covers 8-10% of the image. The default pen of
 * 3.2 px matches that.
 */
export interface LineImageOptions {
  readonly height?: number;
  readonly penWidth?: number;
  readonly margin?: number;
  readonly maxWidth?: number;
  /** Mirror horizontally (Arabic script): the recognizer then reads left to right. */
  readonly rtl?: boolean;
}

export interface LineImage {
  /** Row-major (height, width) float32, ink = 1. */
  readonly data: Float32Array;
  readonly width: number;
  readonly height: number;
  /** Image column (before mirroring) of an ink x coordinate: links model frames back to strokes. */
  readonly column: (x: number) => number;
}

export function renderLineImage(strokes: readonly Stroke[], o: LineImageOptions = {}): LineImage {
  const H = o.height ?? 64, pen = o.penWidth ?? 3.2, margin = o.margin ?? 2, maxW = o.maxWidth ?? 2400;
  const pts = strokes.flatMap((s) => s.points);
  if (pts.length === 0) return { data: new Float32Array(H * 8), width: 8, height: H, column: () => 0 };
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of pts) {
    x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y);
  }
  const inner = H - 2 * margin - pen;
  let scale = inner / Math.max(y1 - y0, 1e-6);
  // a nearly flat line (a dash) would otherwise be scaled up enormously: cap at the width limit
  scale = Math.min(scale, (maxW - 2 * margin - pen) / Math.max(x1 - x0, 1e-6));
  if (!isFinite(scale) || scale <= 0) scale = 1;
  const width = Math.max(8, Math.min(maxW, Math.ceil((x1 - x0) * scale + 2 * margin + pen)));
  const offY = (H - (y1 - y0) * scale) / 2;
  const off = margin + pen / 2;
  const data = new Float32Array(H * width);
  const r = pen / 2;
  const X = (x: number) => (x - x0) * scale + off;
  const Y = (y: number) => (y - y0) * scale + offY;
  for (const s of strokes) {
    const P = s.points.map((p) => [X(p.x), Y(p.y)] as const);
    const segs = P.length === 1 ? [[P[0]!, P[0]!]] : P.slice(1).map((q, i) => [P[i]!, q]);
    for (const [[ax, ay], [bx, by]] of segs as [readonly [number, number], readonly [number, number]][]) {
      const minX = Math.max(0, Math.floor(Math.min(ax, bx) - r - 1)), maxX = Math.min(width - 1, Math.ceil(Math.max(ax, bx) + r + 1));
      const minY = Math.max(0, Math.floor(Math.min(ay, by) - r - 1)), maxY = Math.min(H - 1, Math.ceil(Math.max(ay, by) + r + 1));
      const dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          const px = x + 0.5, py = y + 0.5;
          const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
          const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
          const v = Math.max(0, Math.min(1, r + 0.5 - d));
          const i = y * width + (o.rtl ? width - 1 - x : x);
          if (v > data[i]!) data[i] = v;
        }
      }
    }
  }
  return { data, width, height: H, column: X };
}
