// Hand-drawn lanes (Setup → Draw lane; analytics from services/lanes.py → overlay/lanes.json).
// laneGeom mirrors core/lanes.py: both edges resampled by arc length, the right edge turned round
// if it was clicked the other way, centre line + direction arrows for drawing.
import type { Row } from "./loader";

type P = [number, number];
export const LANE_PALETTE = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#22b8cf",
  "#9085e9", "#e66767", "#7048e8", "#a3be8c", "#f08c00", "#0ca30c"];
export const laneColor = (c: string | undefined, i: number) =>
  c && /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.test(c) ? c : LANE_PALETTE[i % LANE_PALETTE.length];

function resample(pts: P[], n = 40): P[] {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const L = cum[cum.length - 1];
  if (L <= 0) return Array.from({ length: n }, () => [...pts[0]] as P);
  const out: P[] = [];
  let k = 0;
  for (let j = 0; j < n; j++) {
    const s = (L * j) / (n - 1);
    while (k < cum.length - 2 && cum[k + 1] < s) k++;
    const u = (s - cum[k]) / Math.max(1e-9, cum[k + 1] - cum[k]);
    out.push([pts[k][0] + u * (pts[k + 1][0] - pts[k][0]), pts[k][1] + u * (pts[k + 1][1] - pts[k][1])]);
  }
  return out;
}

export interface LaneGeom { polygon: P[]; centre: P[]; arrows: [number, number, number][]; label: P }

export function laneGeom(left: P[], right: P[]): LaneGeom | null {
  if (left.length < 2 || right.length < 2) return null;
  const L = resample(left);
  let R = resample(right);
  const d = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  if (d(L[0], R[R.length - 1]) + d(L[L.length - 1], R[0]) < d(L[0], R[0]) + d(L[L.length - 1], R[R.length - 1])) R = [...R].reverse();
  const centre = L.map((p, i) => [(p[0] + R[i][0]) / 2, (p[1] + R[i][1]) / 2] as P);
  const cum = [0];
  for (let i = 1; i < centre.length; i++) cum.push(cum[i - 1] + d(centre[i], centre[i - 1]));
  const len = cum[cum.length - 1];
  const arrows: [number, number, number][] = [];
  for (let f = 0.1; f < 1; f += 0.2) {
    const s = f * len;
    let k = 0;
    while (k < cum.length - 2 && cum[k + 1] < s) k++;
    const u = (s - cum[k]) / Math.max(1e-9, cum[k + 1] - cum[k]);
    const a = centre[k], b = centre[k + 1];
    arrows.push([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1]), (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI]);
  }
  return { polygon: [...L, ...[...R].reverse()], centre, arrows, label: centre[Math.floor(centre.length / 2)] };
}

// ---- analytics file
export interface LaneSummary {
  vehicles: number; by_class: Record<string, number>; mean_kmh: number | null; mean_occ: number; peak_occ: number;
  band_share: [number, number, number]; mean_travel_s: number | null;
}
export interface LaneInfo {
  id: string; name: string; color: string; polygon: P[]; centre: P[]; arrows: [number, number, number][];
  label: P; length_px: number; width_px: number; summary: LaneSummary;
}
export interface LanesData {
  version: number; complete: boolean; bands: [number, number]; step_s: number; lanes: LaneInfo[];
  series: { t: number[] } & Record<string, { occ: number[]; now: number[]; kmh: (number | null)[]; new: number[] }>;
  members: Record<string, [number, number, number, number, number | null, number][]>;
  transitions: [string, string, number][];
}

export class LanesModel {
  private paths = new Map<string, Path2D>();
  constructor(public data: LanesData) {}

  path(l: LaneInfo): Path2D {
    let p = this.paths.get(l.id);
    if (!p) {
      p = new Path2D();
      l.polygon.forEach(([x, y], i) => (i ? p!.lineTo(x, y) : p!.moveTo(x, y)));
      p.closePath();
      this.paths.set(l.id, p);
    }
    return p;
  }

  /** Vehicles that used the lane up to video time t (members sorted by entry time). */
  countAt(id: string, t: number, hidden?: Set<number>): number {
    const m = this.data.members[id] ?? [];
    let lo = 0, hi = m.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (m[mid][2] <= t) lo = mid + 1; else hi = mid; }
    const ids = new Set<number>();
    for (let i = 0; i < lo; i++) if (!hidden?.has(m[i][1])) ids.add(m[i][0]);
    return ids.size;
  }

  /** The once-a-second values at time t. */
  at(id: string, t: number): { occ: number; now: number; kmh: number | null } | null {
    const s = this.data.series[id];
    const ts = this.data.series.t;
    if (!s || !ts.length) return null;
    let lo = 0, hi = ts.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid + 1; else hi = mid; }
    const i = Math.max(0, lo - 1);
    return { occ: s.occ[i], now: s.now[i], kmh: s.kmh[i] };
  }

  /** Lane under an image point (topmost drawn), for tooltips. */
  hit(x: number, y: number): LaneInfo | null {
    for (const l of [...this.data.lanes].reverse()) {
      const r = l.polygon;
      let inside = false;
      for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
        const [xi, yi] = r[i], [xj, yj] = r[j];
        if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
      if (inside) return l;
    }
    return null;
  }

  band(occ: number): number {
    const [b0, b1] = this.data.bands ?? [0.08, 0.2];
    return occ < b0 ? 0 : occ < b1 ? 1 : 2;
  }
}

export type { Row };

// ---- freehand drawing: one stroke along the middle of the lane -> a lane of a given width
function simplifyRdp(pts: P[], eps: number): P[] {
  if (pts.length < 3) return pts;
  const [a, b] = [pts[0], pts[pts.length - 1]];
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
  let k = -1, dmax = 0;
  for (let i = 1; i < pts.length - 1; i++) {
    const d = Math.abs(dy * pts[i][0] - dx * pts[i][1] + b[0] * a[1] - b[1] * a[0]) / L;
    if (d > dmax) { dmax = d; k = i; }
  }
  if (dmax <= eps) return [a, b];
  return [...simplifyRdp(pts.slice(0, k + 1), eps).slice(0, -1), ...simplifyRdp(pts.slice(k), eps)];
}

function chaikin(pts: P[], n = 2): P[] {
  let a = pts;
  for (let r = 0; r < n && a.length > 2; r++) {
    const out: P[] = [a[0]];
    for (let i = 0; i < a.length - 1; i++) {
      out.push([0.75 * a[i][0] + 0.25 * a[i + 1][0], 0.75 * a[i][1] + 0.25 * a[i + 1][1]]);
      out.push([0.25 * a[i][0] + 0.75 * a[i + 1][0], 0.25 * a[i][1] + 0.75 * a[i + 1][1]]);
    }
    out.push(a[a.length - 1]);
    a = out;
  }
  return a;
}

/** A hand-drawn stroke (in the direction of travel) -> a smooth centre line. */
export function smoothStroke(pts: P[], width: number): P[] {
  const dedup: P[] = [];
  for (const p of pts) if (!dedup.length || Math.hypot(p[0] - dedup[dedup.length - 1][0], p[1] - dedup[dedup.length - 1][1]) > 3) dedup.push(p);
  if (dedup.length < 2) return dedup;
  const simple = simplifyRdp(dedup, Math.max(2, width * 0.12));
  return chaikin(simple, 3).map(([x, y]) => [Math.round(x), Math.round(y)] as P);
}

/** Left and right edges `width` apart around a centre line (left = left of the travel direction). */
export function edgesFromCentre(centre: P[], width: number): { left: P[]; right: P[] } {
  const h = width / 2, n = centre.length;
  const left: P[] = [], right: P[] = [];
  for (let i = 0; i < n; i++) {
    const a = centre[Math.max(0, i - 1)], b = centre[Math.min(n - 1, i + 1)];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    const nx = dy / L, ny = -dx / L;                   // image y points down: (dy, -dx) is to the left
    left.push([Math.round(centre[i][0] + nx * h), Math.round(centre[i][1] + ny * h)]);
    right.push([Math.round(centre[i][0] - nx * h), Math.round(centre[i][1] - ny * h)]);
  }
  return { left, right };
}

/** Area of a polygon (shoelace), for lane suggestions from the detected traffic areas. */
export function polygonArea(poly: P[]): number {
  let a = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) a += (poly[j][0] + poly[i][0]) * (poly[j][1] - poly[i][1]);
  return Math.abs(a / 2);
}

/** Change a lane's width in place, keeping its shape: each edge point moves away from / towards
 *  the centre line by the same factor, so lanes found from traffic keep their taper (narrower in
 *  the distance). Brush lanes (no per-point widths) are rebuilt at the new width. */
export function scaleLaneWidth(l: { left: P[]; right: P[]; centre?: P[] | null; width_px?: number | null }, w: number) {
  const c = l.centre, old = l.width_px;
  if (!c || !old || old <= 0 || w <= 0) return;
  if (l.left.length === c.length && l.right.length === c.length) {
    const k = w / old;
    const sc = (e: P[]) => e.map(([x, y], i) => [Math.round(c[i][0] + (x - c[i][0]) * k), Math.round(c[i][1] + (y - c[i][1]) * k)] as P);
    l.left = sc(l.left);
    l.right = sc(l.right);
  } else {
    const ed = edgesFromCentre(c, w);
    l.left = ed.left;
    l.right = ed.right;
  }
  l.width_px = Math.round(w * 10) / 10;
}

/** Centre-line points that get a drag handle in Setup (about every 5th point, both ends). */
export function bendHandles(n: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n - 1; i += 5) out.push(i);
  out.push(n - 1);
  return out;
}

/** Drag centre point `ci` to `p`: nearby points follow with a smooth fall-off (the lane bends, it
 *  does not kink), and both edges move with their centre point, so the width and taper stay. */
export function bendLane(l: { left: P[]; right: P[]; centre?: P[] | null }, ci: number, p: P, sigma?: number) {
  const c = l.centre;
  if (!c || ci < 0 || ci >= c.length) return;
  // the two end dots stretch the lane (longer / shorter) smoothly; the inner dots bend it locally
  sigma ??= ci === 0 || ci === c.length - 1 ? c.length / 3 : 4.5;
  const dx = p[0] - c[ci][0], dy = p[1] - c[ci][1];
  const same = l.left.length === c.length && l.right.length === c.length;
  const mv = (q: P, w: number): P => [Math.round(q[0] + dx * w), Math.round(q[1] + dy * w)];
  l.centre = c.map((q, k) => mv(q, Math.exp(-0.5 * ((k - ci) / sigma) ** 2)));
  if (same) {
    l.left = l.left.map((q, k) => mv(q, Math.exp(-0.5 * ((k - ci) / sigma) ** 2)));
    l.right = l.right.map((q, k) => mv(q, Math.exp(-0.5 * ((k - ci) / sigma) ** 2)));
  }
}

/** Move a whole lane by (dx, dy) image pixels. */
export function moveLane(l: { left: P[]; right: P[]; centre?: P[] | null }, dx: number, dy: number) {
  const mv = (a: P[]) => a.map(([x, y]) => [Math.round(x + dx), Math.round(y + dy)] as P);
  l.left = mv(l.left);
  l.right = mv(l.right);
  if (l.centre) l.centre = mv(l.centre);
}

/** Apply a point mapping (move / resize / rotate from the Setup resize box) to a whole lane; the
 *  stored width follows the new size. */
export function transformLane(l: { left: P[]; right: P[]; centre?: P[] | null; width_px?: number | null }, f: (p: P) => P) {
  const m = (a: P[]) => a.map((p) => { const [x, y] = f(p); return [Math.round(x), Math.round(y)] as P; });
  l.left = m(l.left);
  l.right = m(l.right);
  if (l.centre) l.centre = m(l.centre);
  if (l.width_px && l.left.length === l.right.length) {
    const w = l.left.map((p, i) => Math.hypot(p[0] - l.right[i][0], p[1] - l.right[i][1])).sort((a, b) => a - b);
    l.width_px = Math.round(w[Math.floor(w.length / 2)] * 10) / 10;
  }
}

/** Width grip at centre point `mid` dragged to `p`: the lane's width becomes twice the distance
 *  from the centre there (the whole lane scales, keeping its taper). */
export function widthFromGrip(l: { left: P[]; right: P[]; centre?: P[] | null; width_px?: number | null }, mid: number, p: P) {
  const c = l.centre;
  if (!c || !l.width_px || l.left.length !== c.length || l.right.length !== c.length) return;
  const here = Math.hypot(l.left[mid][0] - l.right[mid][0], l.left[mid][1] - l.right[mid][1]);
  const want = Math.max(6, 2 * Math.hypot(p[0] - c[mid][0], p[1] - c[mid][1]));
  if (here > 0) scaleLaneWidth(l, (l.width_px * want) / here);
}
