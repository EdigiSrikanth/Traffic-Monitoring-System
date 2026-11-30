// "Road density" layer: the road split into one area per direction of traffic (learned by
// services/roadsections.py into overlay/sections.json), each stretch coloured from how packed AND
// how slow it is right now. Same maths as core/roadsections.py SectionsModel (server downloads).
//
// occupancy(stretch) = road area covered by vehicle footprints (lower half of the box) inside
// the stretch / its area (footprints clipped exactly to the label-grid cells, a cell never above
// 100 %, persons and hidden classes never count); speed(stretch) = mean km/h of the vehicles
// standing in it. Both averaged over a short window, then one rule for every section (levelOf):
// red = packed (>= bands[1]) and slow (< slow_kmh); yellow = packed but moving, or busy
// (>= bands[0]) and slow; green = free. No calibrated speed: coverage alone.
import type { Row } from "./loader";

export interface SectionSlice { id: number; polygons: [number, number][][] }
export interface Section {
  id: string; kind: "direction" | "junction"; heading_deg: number | null; arrow_deg: number | null;
  badge: [number, number]; flow?: [number, number][] | null; slices: SectionSlice[];
  /** flow arrow of a main direction (core/roadsections.add_arrows) */
  major?: boolean; share?: number; arrow?: [number, number][] | null; arrow_line?: [number, number][] | null;
  members: [number, number, number][];          // [track id, class index, time it entered (s)]
}
export interface SectionEpoch { id: number; t_start: number; t_end: number | null; labels: string; sections: Section[] }
export interface SectionsData {
  version: number; complete: boolean; grid: { cell: number; w: number; h: number };
  bands: [number, number]; slow_kmh?: number; slice_m?: number; epochs: SectionEpoch[];
}

export type BadgeMode = "total" | "now" | "both" | "off";
export interface SectionsOpts { badge: BadgeMode; window: number; opacity: number }
export const DEFAULT_SECTIONS_OPTS: SectionsOpts = { badge: "total", window: 2, opacity: 0.3 };

export const BAND_RGB: [number, number, number][] = [[12, 163, 12], [250, 178, 25], [208, 59, 59]];
export const BAND_NAMES = ["free", "busy", "jammed"];
export const bandOf = (occ: number, bands: [number, number]) => (occ < bands[0] ? 0 : occ < bands[1] ? 1 : 2);
/** 0 free / 1 busy / 2 jammed from coverage AND speed (nan speed: coverage alone). */
export function levelOf(occ: number, kmh: number, bands: [number, number], slowKmh: number): number {
  if (!Number.isFinite(kmh)) return bandOf(occ, bands);
  const packed = occ >= bands[1], busy = occ >= bands[0], slow = kmh < slowKmh;
  if (packed && slow) return 2;
  if (packed || (busy && slow)) return 1;
  return 0;
}

export interface Epoch {
  raw: SectionEpoch; labels: Uint8Array; sliceSec: Int32Array; cells: Float64Array;
  paths: Map<number, Path2D>; t0: number; t1: number | null;
}
export interface Stats { occ: Float64Array; now: Int32Array<ArrayBufferLike>; spd: Float64Array; nsp: Float64Array }
/** A window: mean occupancy and mean km/h (NaN = no speed) per stretch, vehicles now per section. */
export interface WinStats { occ: Float64Array; now: Int32Array<ArrayBufferLike>; kmh: Float64Array }

const FADE_TAU = 0.15;           // s of video time: ~0.5 s to settle between two computed colours

export class SectionsModel {
  bands: [number, number];
  slowKmh: number;
  cell: number; gw: number; gh: number;
  epochs: Epoch[];
  private person: Set<number>;
  private cache = new Map<string, Stats>();
  private fade = new Map<number, [number, number, number]>();
  private fadeT: number | null = null;
  /** The last computed window for the frame being shown (tooltip). */
  last: { ep: Epoch; occ: Float64Array; now: Int32Array<ArrayBufferLike>; kmh: Float64Array; t: number } | null = null;

  constructor(public data: SectionsData, classes: string[]) {
    this.bands = data.bands ?? [0.08, 0.2];
    this.slowKmh = data.slow_kmh ?? 10;
    this.cell = data.grid.cell; this.gw = data.grid.w; this.gh = data.grid.h;
    this.person = new Set(classes.flatMap((c, i) => (c === "person" ? [i] : [])));
    this.epochs = data.epochs.map((ep) => {
      const bin = atob(ep.labels);
      const labels = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) labels[i] = bin.charCodeAt(i);
      let n = 0;
      for (const s of ep.sections) for (const sl of s.slices) n = Math.max(n, sl.id);
      const sliceSec = new Int32Array(n + 1).fill(-1);
      const paths = new Map<number, Path2D>();
      ep.sections.forEach((s, si) => s.slices.forEach((sl) => {
        sliceSec[sl.id] = si;
        const p = new Path2D();
        for (const poly of sl.polygons) {
          poly.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
          p.closePath();
        }
        paths.set(sl.id, p);
      }));
      const cells = new Float64Array(n + 1);
      for (const v of labels) if (v <= n) cells[v] += 1;
      return { raw: ep, labels, sliceSec, cells, paths, t0: ep.t_start, t1: ep.t_end };
    });
  }

  epochAt(t: number): Epoch | null {
    for (const ep of this.epochs) if (ep.t0 <= t + 1e-9 && (ep.t1 == null || t < ep.t1)) return ep;
    return null;
  }

  /** Occupancy per stretch id (index 0 unused) and vehicles now per section, for one frame. */
  frameStats(ep: Epoch, rows: Row[], hidden: Set<number>): Stats {
    const c = this.cell, gw = this.gw, gh = this.gh;
    const cov = new Map<number, number>();
    const now = new Int32Array(ep.raw.sections.length);
    const spd = new Float64Array(ep.cells.length), nsp = new Float64Array(ep.cells.length);
    for (const r of rows) {
      if (this.person.has(r[1]) || hidden.has(r[1])) continue;
      const x1 = r[2], y1 = r[3], x2 = r[4], y2 = r[5], ym = (y1 + y2) / 2;
      const cx0 = Math.max(0, Math.floor(x1 / c)), cx1 = Math.min(gw - 1, Math.floor((x2 - 1e-9) / c));
      const cy0 = Math.max(0, Math.floor(ym / c)), cy1 = Math.min(gh - 1, Math.floor((y2 - 1e-9) / c));
      for (let cy = cy0; cy <= cy1; cy++) {
        const oy = Math.min(y2, (cy + 1) * c) - Math.max(ym, cy * c);
        if (oy <= 0) continue;
        for (let cx = cx0; cx <= cx1; cx++) {
          const ox = Math.min(x2, (cx + 1) * c) - Math.max(x1, cx * c);
          if (ox <= 0) continue;
          const k = cy * gw + cx;
          if (ep.labels[k]) cov.set(k, (cov.get(k) ?? 0) + ox * oy);
        }
      }
      const gx = Math.floor((x1 + x2) / 2 / c), gy = Math.floor(y2 / c);
      if (gx >= 0 && gx < gw && gy >= 0 && gy < gh) {
        const sl = ep.labels[gy * gw + gx];
        const s = sl ? ep.sliceSec[sl] ?? -1 : -1;
        if (s >= 0) now[s]++;
        if (sl && r[6] >= 0) { spd[sl] += r[6] / 10; nsp[sl]++; }
      }
    }
    const occ = new Float64Array(ep.cells.length);
    const full = c * c;
    for (const [k, a] of cov) occ[ep.labels[k]] += Math.min(a, full);
    for (let i = 1; i < occ.length; i++) occ[i] = ep.cells[i] > 0 ? occ[i] / (ep.cells[i] * full) : 0;
    occ[0] = 0;
    return { occ, now, spd, nsp };
  }

  /** Mean occupancy and km/h over [t - window, t] (0 = this frame only) + vehicles now. */
  windowStats(ep: Epoch, rowsOf: (f: number) => Row[], frame: number, fps: number, windowS: number,
              hidden: Set<number>): WinStats {
    const n = Math.max(0, Math.round(windowS * fps));
    const hk = [...hidden].sort().join(",");
    const acc = new Float64Array(ep.cells.length);
    const spd = new Float64Array(ep.cells.length), nsp = new Float64Array(ep.cells.length);
    let k = 0, now: Int32Array<ArrayBufferLike> = new Int32Array(ep.raw.sections.length);
    for (let f = frame - n; f <= frame; f++) {
      const key = `${ep.raw.id}|${f}|${hk}`;
      let st = this.cache.get(key);
      if (!st) {
        st = this.frameStats(ep, rowsOf(f), hidden);
        this.cache.set(key, st);
      }
      for (let i = 0; i < acc.length; i++) { acc[i] += st.occ[i]; spd[i] += st.spd[i]; nsp[i] += st.nsp[i]; }
      if (f === frame) now = st.now;
      k++;
    }
    if (this.cache.size > 3000) {                // keep the most recent frames
      const keys = [...this.cache.keys()].sort((a, b) => +a.split("|")[1] - +b.split("|")[1]);
      for (const key of keys.slice(0, this.cache.size - 1500)) this.cache.delete(key);
    }
    const kmh = new Float64Array(acc.length);
    for (let i = 0; i < acc.length; i++) {
      acc[i] /= Math.max(1, k);
      kmh[i] = nsp[i] > 0 ? spd[i] / nsp[i] : NaN;
    }
    return { occ: acc, now, kmh };
  }

  /** Vehicles that used each section up to time t (members are sorted by entry time). */
  totalsAt(ep: Epoch, t: number, hidden: Set<number>): number[] {
    return ep.raw.sections.map((s) => {
      const m = s.members;
      let lo = 0, hi = m.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (m[mid][2] <= t) lo = mid + 1;
        else hi = mid;
      }
      if (!hidden.size) return lo;
      let n = 0;
      for (let i = 0; i < lo; i++) if (!hidden.has(m[i][1])) n++;
      return n;
    });
  }

  totalsByClass(ep: Epoch, si: number, t: number, hidden: Set<number>): Map<number, number> {
    const out = new Map<number, number>();
    for (const r of ep.raw.sections[si].members) {
      if (r[2] > t) break;
      if (!hidden.has(r[1])) out.set(r[1], (out.get(r[1]) ?? 0) + 1);
    }
    return out;
  }

  /** Colour shown per stretch: eases towards the computed band colour; snaps after a seek. */
  level(occ: number, kmh: number) { return levelOf(occ, kmh, this.bands, this.slowKmh); }

  colours(t: number, st: WinStats, ids: Iterable<number>): Map<number, [number, number, number]> {
    const snap = this.fadeT == null || t < this.fadeT || t - this.fadeT > 1;
    const k = snap ? 1 : 1 - Math.exp(-(t - (this.fadeT as number)) / FADE_TAU);
    const out = new Map<number, [number, number, number]>();
    for (const id of ids) {
      const target = BAND_RGB[this.level(st.occ[id], st.kmh[id])];
      const cur = this.fade.get(id);
      const c: [number, number, number] = cur && !snap
        ? [cur[0] + (target[0] - cur[0]) * k, cur[1] + (target[1] - cur[1]) * k, cur[2] + (target[2] - cur[2]) * k]
        : [...target];
      this.fade.set(id, c);
      out.set(id, c);
    }
    this.fadeT = t;
    return out;
  }

  /** Section and stretch under an image point (-1 when none). */
  hit(ep: Epoch, x: number, y: number): { si: number; slice: number } {
    const gx = Math.floor(x / this.cell), gy = Math.floor(y / this.cell);
    if (gx < 0 || gy < 0 || gx >= this.gw || gy >= this.gh) return { si: -1, slice: 0 };
    const sl = ep.labels[gy * this.gw + gx];
    return { si: sl ? ep.sliceSec[sl] ?? -1 : -1, slice: sl };
  }
}

/** (x, y, heading) at `frac` of a polyline's length (mirror of core/roadsections.point_on_line). */
export function pointOnLine(line: [number, number][], frac: number): [number, number, number] {
  const seg: number[] = [];
  let L = 0;
  for (let i = 1; i < line.length; i++) { const l = Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]); seg.push(l); L += l; }
  if (L <= 0) return [line[0][0], line[0][1], 0];
  const target = frac * L;
  let acc = 0;
  for (let i = 0; i < seg.length; i++) {
    if (acc + seg[i] >= target || i === seg.length - 1) {
      const u = seg[i] ? Math.min(1, Math.max(0, (target - acc) / seg[i])) : 0;
      const a = line[i], b = line[i + 1];
      return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, Math.atan2(b[1] - a[1], b[0] - a[0])];
    }
    acc += seg[i];
  }
  return [line[line.length - 1][0], line[line.length - 1][1], 0];
}

/** Top-left of a w x h badge on the flow line: 50 % of its length, else 35 / 65 / 20 / 80 %. */
export function placeBadge(line: [number, number][], w: number, h: number, placed: [number, number, number, number][]): [number, number] {
  let best: [number, number, number, number] | null = null;
  for (const f of [0.5, 0.35, 0.65, 0.2, 0.8]) {
    const [x, y] = pointOnLine(line, f);
    const box: [number, number, number, number] = [x - w / 2, y - h / 2, x + w / 2, y + h / 2];
    if (!best) best = box;
    if (placed.every((q) => box[2] <= q[0] || box[0] >= q[2] || box[3] <= q[1] || box[1] >= q[3])) { best = box; break; }
  }
  placed.push(best!);
  return [best![0], best![1]];
}

/** Compass-free arrow for an image heading (y down). */
export function arrowChar(deg: number | null): string {
  if (deg == null) return "✣";
  const a = ((deg % 360) + 360) % 360;
  return ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"][Math.round(a / 45) % 8];
}
