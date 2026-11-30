// The whole-clip Heatmap (services/heatmap.py -> heat.json + heat_e<N>.bin.gz), drawn under
// everything. Same maths as core/heatgrid.py heat_rgba: blur the numerators and the weights
// separately on the grid (5-tap Gaussian, sigma 1 cell), upsample them bilinearly to ~2 px, divide,
// then pick one of three colours (no in-between hue); alpha from coverage, feathered at the edges.
// One cached bitmap per epoch x mode x opacity: a frame costs a single drawImage.
import { apiBytes } from "../api";
import { bandColor, ColorBy, HEAT_RGB, HeatScale, DEFAULT_SCALE } from "./heatScale";

/** One hexagon: centre x, y, 6 corners (x0, y0, ...), vehicles, km/h, occupied share. */
export type Hex = [number, number, number[], number, number | null, number | null];
export interface HexLayer { size_m: number | null; ground: boolean; vol_p90: number; hexes: Hex[] }
export interface HeatEpoch {
  id: number; t_start: number; t_end: number | null; file: string; observed_s: number; painted?: boolean; hex?: HexLayer;
  /** the Density view's finer honeycomb (~2.5 m) over the video */
  cells?: HexLayer;
}
/** By vehicle volume (log), quantised: the same 4 levels as core/hexgrid.py ALPHA_LEVELS. */
export const HEX_ALPHA = [0.30, 0.38, 0.46, 0.55];
export function hexLevel(v: number, p90: number): number {
  const x = Math.log1p(Math.max(0, v)) / Math.log1p(Math.max(1, p90));
  return Math.min(3, Math.max(0, Math.floor(x * 4)));
}
/** "cells": the Density view's honeycomb (default); "smooth": the soft map; "hex": the 5 m map honeycomb. */
export type HeatStyle = "cells" | "hex" | "smooth";
/** Cell look, as core/hexgrid.py CELL_*: light cells faint, moderate / heavy solid; light-tinted borders. */
export const CELL_FILL = [0.14, 0.42, 0.55], CELL_LEVEL_STEP = 0.04, CELL_EDGE = [0.35, 0.70, 0.80];
export const cellEdgeRgb = (c: number[]) => c.map((x) => Math.min(255, Math.floor(x * 0.5 + 128)));
export interface HeatHeader {
  version: number; cols: number; rows: number; cell_px: number; speed: boolean; complete: boolean;
  updated_until_s?: number; heat_scale: HeatScale; default_color_by: ColorBy; default_style?: HeatStyle;
  epochs: HeatEpoch[];
}
interface Arrays { passes: Float32Array; speedSum: Float32Array; occ: Float32Array; speedN: Float32Array }

const G = (() => { const k = [-2, -1, 0, 1, 2].map((x) => Math.exp(-0.5 * x * x)); const s = k.reduce((a, b) => a + b); return k.map((x) => x / s); })();
const MIN_P = 0.3;

function gauss(a: Float32Array, w: number, h: number): Float32Array {
  const t = new Float32Array(a.length), o = new Float32Array(a.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -2; k <= 2; k++) { const xx = x + k; if (xx >= 0 && xx < w) s += a[y * w + xx] * G[k + 2]; }
    t[y * w + x] = s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let s = 0;
    for (let k = -2; k <= 2; k++) { const yy = y + k; if (yy >= 0 && yy < h) s += t[yy * w + x] * G[k + 2]; }
    o[y * w + x] = s;
  }
  return o;
}

/** Bilinear upsample by f (pixel-centre aligned, as cv2.resize INTER_LINEAR). */
function upsample(a: Float32Array, w: number, h: number, f: number): Float32Array {
  if (f === 1) return a;
  const W = w * f, H = h * f, o = new Float32Array(W * H);
  for (let Y = 0; Y < H; Y++) {
    const sy = Math.min(h - 1, Math.max(0, (Y + 0.5) / f - 0.5)), y0 = Math.floor(sy), y1 = Math.min(h - 1, y0 + 1), fy = sy - y0;
    for (let X = 0; X < W; X++) {
      const sx = Math.min(w - 1, Math.max(0, (X + 0.5) / f - 0.5)), x0 = Math.floor(sx), x1 = Math.min(w - 1, x0 + 1), fx = sx - x0;
      const a0 = a[y0 * w + x0] * (1 - fx) + a[y0 * w + x1] * fx, a1 = a[y1 * w + x0] * (1 - fx) + a[y1 * w + x1] * fx;
      o[Y * W + X] = a0 * (1 - fy) + a1 * fy;
    }
  }
  return o;
}

export const upFactor = (cellPx: number) => Math.max(1, Math.round(cellPx / 2));

export class HeatModel {
  scale: HeatScale;
  private arrays = new Map<number, Arrays>();
  private pending = new Map<number, Promise<void>>();
  private bitmaps = new Map<string, HTMLCanvasElement | OffscreenCanvas | null>();
  private values = new Map<string, Float32Array>();
  onLoad: () => void = () => {};

  constructor(public head: HeatHeader, private base: string, private q: string) {
    this.scale = head.heat_scale ?? DEFAULT_SCALE;
  }

  epochAt(t: number): HeatEpoch | null {
    for (const e of this.head.epochs)
      if (e.t_start <= t + 1e-9 && (e.t_end == null || t < e.t_end)) return e.painted === false ? null : e;
    return null;
  }

  /** Load an epoch's arrays (once); false while loading. */
  ready(e: HeatEpoch): boolean {
    if (this.arrays.has(e.id)) return true;
    if (!this.pending.has(e.id)) {
      const p = apiBytes(`${this.base}/${e.file}${this.q}`).then((buf) => {
        const n = this.head.rows * this.head.cols;
        const dv = new DataView(buf);
        const f32 = (off: number) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = dv.getFloat32(off + 4 * i, true); return a; };
        const u16 = (off: number) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = dv.getUint16(off + 2 * i, true); return a; };
        this.arrays.set(e.id, { passes: u16(0), speedSum: f32(2 * n), occ: f32(6 * n), speedN: u16(10 * n) });
        this.onLoad();
      }).catch(() => {}).finally(() => this.pending.delete(e.id));
      this.pending.set(e.id, p);
    }
    return false;
  }

  /** Load every painted epoch (downloads need the map from the first frame). */
  async loadAll(): Promise<void> {
    for (const e of this.head.epochs) if (e.painted !== false) { this.ready(e); await this.pending.get(e.id); }
  }

  /** (value, P) at grid x f: value = km/h or share of time (NaN outside the painted shape). */
  private fields(e: HeatEpoch, mode: ColorBy, f: number): { v: Float32Array; P: Float32Array } {
    const a = this.arrays.get(e.id)!, w = this.head.cols, h = this.head.rows;
    const up = (x: Float32Array) => upsample(gauss(x, w, h), w, h, f);
    const P = up(a.passes);
    const v = new Float32Array(P.length);
    if (mode === "speed") {
      const S = up(a.speedSum), N = up(a.speedN);
      for (let i = 0; i < v.length; i++) v[i] = P[i] >= MIN_P && N[i] > 0.05 ? S[i] / Math.max(N[i], 1e-6) : NaN;
    } else {
      const O = up(a.occ), obs = e.observed_s;
      for (let i = 0; i < v.length; i++) v[i] = P[i] >= MIN_P && obs > 0 ? O[i] / obs : NaN;
    }
    return { v, P };
  }

  /** The heat value under an image point (Density colouring of trails); NaN if none. */
  valueAt(e: HeatEpoch, mode: ColorBy, x: number, y: number): number {
    if (!this.arrays.has(e.id)) return NaN;
    const key = `${e.id}|${mode}`;
    let v = this.values.get(key);
    if (!v) { v = this.fields(e, mode, 1).v; this.values.set(key, v); }
    const gx = Math.floor(x / this.head.cell_px), gy = Math.floor(y / this.head.cell_px);
    if (gx < 0 || gy < 0 || gx >= this.head.cols || gy >= this.head.rows) return NaN;
    return v[gy * this.head.cols + gx];
  }

  private bitmap(e: HeatEpoch, mode: ColorBy, opacity: number) {
    const key = `${e.id}|${mode}|${opacity.toFixed(2)}`;
    if (this.bitmaps.has(key)) return this.bitmaps.get(key)!;
    const f = upFactor(this.head.cell_px), W = this.head.cols * f, H = this.head.rows * f;
    const { v, P } = this.fields(e, mode, f);
    const inShape: number[] = [];
    const band = new Int8Array(v.length);
    for (let i = 0; i < v.length; i++) { band[i] = bandColor(mode, v[i], this.scale); if (band[i] >= 0) inShape.push(P[i]); }
    inShape.sort((a, b) => a - b);
    const p90 = inShape.length ? inShape[Math.floor(0.9 * (inShape.length - 1))] : 1;
    const lp = Math.log1p(Math.max(p90, 1e-6));
    const img = new ImageData(W, H);
    for (let i = 0; i < v.length; i++) {
      const b = band[i];
      if (b < 0) continue;
      const al = (0.25 + 0.5 * Math.min(1, Math.log1p(P[i]) / lp)) * opacity * Math.min(1, Math.max(0, (P[i] - MIN_P) / MIN_P));
      const c = HEAT_RGB[b];
      img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2];
      img.data[4 * i + 3] = Math.round(al * 255);
    }
    const cv: HTMLCanvasElement | OffscreenCanvas = typeof OffscreenCanvas !== "undefined"
      ? new OffscreenCanvas(W, H) : Object.assign(document.createElement("canvas"), { width: W, height: H });
    (cv.getContext("2d") as CanvasRenderingContext2D).putImageData(img, 0, 0);
    if (this.bitmaps.size > 8) this.bitmaps.clear();
    this.bitmaps.set(key, cv);
    return cv;
  }

  private hexPaths = new Map<string, { fill: string; stroke: string; path: Path2D }[]>();

  /** The hexagon honeycomb (built by services/heatmap.py), grouped by colour and solidity. */
  private hexGroups(e: HeatEpoch, mode: ColorBy, opacity: number, which: "hex" | "cells" = "hex") {
    const key = `${e.id}|${mode}|${opacity.toFixed(2)}|${which}`;
    let g = this.hexPaths.get(key);
    if (g) return g;
    const groups = new Map<string, { fill: string; stroke: string; path: Path2D }>();
    const X = e[which]!;
    for (const h of X.hexes) {
      const v = mode === "speed" ? h[4] : h[5];
      const b = v == null ? -1 : bandColor(mode, v, this.scale);
      if (b < 0) continue;
      const lv = hexLevel(h[3], X.vol_p90);
      const k = `${b}|${lv}`;
      let grp = groups.get(k);
      if (!grp) {
        const c = HEAT_RGB[b];
        grp = which === "cells"
          ? { fill: `rgba(${c.join(",")},${((CELL_FILL[b] + CELL_LEVEL_STEP * lv) * opacity) / 0.85})`,
              stroke: `rgba(${cellEdgeRgb(c).join(",")},${CELL_EDGE[b]})`, path: new Path2D() }
          : { fill: `rgba(${c.join(",")},${(HEX_ALPHA[lv] * opacity) / 0.85})`,
              stroke: `rgba(${c.map((x) => Math.round(x * 0.6)).join(",")},0.9)`, path: new Path2D() };
        groups.set(k, grp);
      }
      const r = h[2];
      grp.path.moveTo(r[0], r[1]);
      for (let i = 2; i < r.length; i += 2) grp.path.lineTo(r[i], r[i + 1]);
      grp.path.closePath();
    }
    g = [...groups.values()];
    if (this.hexPaths.size > 8) this.hexPaths.clear();
    this.hexPaths.set(key, g);
    return g;
  }

  /** The hexagon under an image point (tooltip), or null. */
  hexAt(t: number, x: number, y: number, which: "hex" | "cells" = "hex"): Hex | null {
    const e = this.epochAt(t);
    const X = e?.[which];
    if (!X) return null;
    for (const h of X.hexes) {
      const r = h[2];
      let inside = false;
      for (let i = 0, j = r.length - 2; i < r.length; j = i, i += 2) {
        const xi = r[i], yi = r[i + 1], xj = r[j], yj = r[j + 1];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
      if (inside) return h;
    }
    return null;
  }

  /** Draw the map for time t (video pixel coordinates). Returns false if nothing to show. */
  draw(ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D, t: number, mode: ColorBy, opacity: number,
       style: HeatStyle = "hex", u = 1): boolean {
    const e = this.epochAt(t);
    if (e && style !== "smooth" && e[style]) {
      const groups = this.hexGroups(e, mode, opacity, style);
      ctx.save();
      for (const g of groups) { ctx.fillStyle = g.fill; ctx.fill(g.path); }
      ctx.lineWidth = 1.2 * Math.max(1, u);
      ctx.lineJoin = "round";
      for (const g of groups) { ctx.strokeStyle = g.stroke; ctx.stroke(g.path); }
      ctx.restore();
      return groups.length > 0;
    }
    if (!e || !this.ready(e)) return false;
    const bm = this.bitmap(e, mode, opacity);
    if (!bm) return false;
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(bm as CanvasImageSource, 0, 0, this.head.cols * this.head.cell_px, this.head.rows * this.head.cell_px);
    ctx.restore();
    return true;
  }
}
