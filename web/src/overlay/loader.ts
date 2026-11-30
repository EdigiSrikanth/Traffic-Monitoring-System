// Overlay data written by the AI worker (services/overlay.py). The browser draws it; the
// server only serves these files. Frame index = round(mediaTime * fps), the worker's clock.
import { api } from "../api";
import { SectionsData, SectionsModel } from "./sections";
import { HeatHeader, HeatModel } from "./heat";
import { LanesData, LanesModel } from "./lanes";

export type Row = [number, number, number, number, number, number, number, number]; // tid cls x1 y1 x2 y2 kmh10 flags
export const F_OVER = 1;
export const F_EDGE = 2;

export interface OverlayIndex {
  version: number; camera_id: string; fps: number; width: number; height: number; chunk_frames: number;
  base_time: string; limit_kmh: number | null; speed_note: string; speed_short?: string; speed_source?: string;
  lines: { id: string; points: [number, number][]; in_label: string; out_label: string; forbidden: string | null }[];
  zones: { id: string; polygon: [number, number][]; kind: string; kinds?: string[] }[];
  classes: string[]; chunks: number[]; start_s: number; processed_until_s: number; done: boolean;
  live?: boolean; session?: string; view_resets?: number[];
}

export type Crossing = [number, string, "in" | "out", string, number, number | null]; // t line dir cls tid kmh
export type TlEvent = [number, string, number | null, string, Record<string, any>]; // t type tid severity payload
export type Vehicle = [number, string, number | null, number | null, number, number, string | null, string | null];
//                     tid    cls     median_kmh     max_kmh        t0      t1      origin         dest

export interface Timeline { crossings: Crossing[]; events: TlEvent[]; vehicles: Vehicle[] }

const name = (k: number) => `c${String(k).padStart(5, "0")}.json.gz`;

export class OverlayStore {
  idx: OverlayIndex;
  tl: Timeline = { crossings: [], events: [], vehicles: [] };
  private frames = new Map<number, Row[]>();     // frame index -> rows (only loaded chunks)
  private loaded = new Map<number, number>();    // chunk -> last use (LRU)
  private pending = new Map<number, Promise<void>>();
  private countCache: { k: number; v: Counts } | null = null;
  /** "Road density" layer (overlay/sections.json); null until it exists. */
  sections: SectionsModel | null = null;
  private sectionsStamp = "";
  /** Whole-clip Heatmap (overlay/heat.json); null until it exists. */
  heat: HeatModel | null = null;
  private heatStamp = "";
  /** Hand-drawn lanes with their analytics (overlay/lanes.json); null when none are drawn. */
  lanes: LanesModel | null = null;
  onLoad: () => void = () => {};

  // live cameras: one overlay per recorded session (?session=...); files: none
  private q: string;

  constructor(private cam: string, idx: OverlayIndex, session?: string | null) {
    this.idx = idx;
    this.q = session ? `?session=${encodeURIComponent(session)}` : "";
  }

  static async open(cam: string, session?: string | null) {
    const q = session ? `?session=${encodeURIComponent(session)}` : "";
    const idx = await api<OverlayIndex>(`/api/cameras/${cam}/overlay/index${q}`);
    const s = new OverlayStore(cam, idx, session);
    await s.refresh(idx);
    return s;
  }

  /** Re-read index + timeline (while a job is still running). */
  async refresh(idx?: OverlayIndex) {
    this.idx = idx ?? (await api<OverlayIndex>(`/api/cameras/${this.cam}/overlay/index${this.q}`));
    this.tl = await api<Timeline>(`/api/cameras/${this.cam}/overlay/timeline${this.q}`);
    this.tl.crossings.sort((a, b) => a[0] - b[0]);
    this.tl.events.sort((a, b) => a[0] - b[0]);
    this.countCache = null;
    if (!this.sections?.data.complete) await this.loadSections();
    if (!this.heat?.head.complete) await this.loadHeat();
    if (!this.lanes?.data.complete) await this.loadLanes();
  }

  async loadLanes(): Promise<boolean> {
    try {
      const d = await api<LanesData>(`/api/cameras/${this.cam}/overlay/lanes${this.q}`);
      this.lanes = d && Array.isArray(d.lanes) && d.lanes.length ? new LanesModel(d) : null;
      return !!this.lanes;
    } catch {
      this.lanes = null;
      return false;
    }
  }

  /** (Re)load heat.json; a new model (fresh arrays) only when it changed. */
  async loadHeat(): Promise<boolean> {
    try {
      const h = await api<HeatHeader>(`/api/cameras/${this.cam}/overlay/heat${this.q}`);
      if (!h || !Array.isArray(h.epochs)) return false;
      const stamp = `${h.updated_until_s}|${h.complete}|${h.epochs.map((e) => `${e.id}:${e.observed_s}`).join(",")}`;
      if (stamp !== this.heatStamp || !this.heat) {
        this.heat = new HeatModel(h, `/api/cameras/${this.cam}/overlay/heat`, this.q);
        this.heat.onLoad = () => this.onLoad();
        this.heatStamp = stamp;
      }
      return true;
    } catch {
      return false;
    }
  }

  /** Ground points (bottom centre) of each track in `frame` over the last `n` frames, with the
   *  live km/h (NaN = none) and whether the box was cut by the frame edge. */
  trailPts(frame: number, n: number): Map<number, { x: number; y: number; kmh: number; edge: boolean; cls: number }[]> {
    const out = new Map<number, { x: number; y: number; kmh: number; edge: boolean; cls: number }[]>();
    for (const r of this.rows(frame)) out.set(r[0], []);
    if (!out.size) return out;
    for (let i = frame - n; i <= frame; i++) {
      for (const r of this.frames.get(i) ?? []) {
        const pts = out.get(r[0]);
        if (pts) pts.push({ x: (r[2] + r[4]) / 2, y: r[5], kmh: r[6] >= 0 ? r[6] / 10 : NaN, edge: (r[7] & F_EDGE) > 0, cls: r[1] });
      }
    }
    return out;
  }

  /** (Re)load sections.json; keeps the current model when nothing changed. */
  async loadSections(): Promise<boolean> {
    try {
      const d = await api<SectionsData & { updated_until_s?: number }>(`/api/cameras/${this.cam}/overlay/sections${this.q}`);
      const stamp = `${d.updated_until_s}|${d.complete}|${d.epochs.length}|${d.epochs.map((e) => e.sections.length).join(",")}`;
      if (stamp !== this.sectionsStamp || !this.sections) {
        this.sections = new SectionsModel(d, this.idx.classes);
        this.sectionsStamp = stamp;
      }
      return true;
    } catch {
      return false;
    }
  }

  /** Ask the server to build the layer for a run processed before it existed. */
  async buildSections() {
    await api(`/api/cameras/${this.cam}/overlay/sections/build${this.q}`, { method: "POST" });
  }

  frameOf(t: number) {
    return Math.round(t * this.idx.fps);
  }

  chunkOf(frame: number) {
    return Math.floor(frame / this.idx.chunk_frames);
  }

  has(frame: number) {
    return this.loaded.has(this.chunkOf(frame));
  }

  /** Make sure the chunks around `frame` are loaded (current, previous for traces, next). */
  ensure(frame: number) {
    const k = this.chunkOf(frame);
    for (const c of [k, k - 1, k + 1]) this.load(c);
    this.loaded.has(k) && this.loaded.set(k, performance.now());
  }

  load(k: number): Promise<void> {
    if (k < 0 || !this.idx.chunks.includes(k)) return Promise.resolve();
    if (this.loaded.has(k)) return Promise.resolve();
    let p = this.pending.get(k);
    if (!p) {
      p = api<{ k: number; f: [number, Row[]][] }>(`/api/cameras/${this.cam}/overlay/chunk/${name(k)}${this.q}`)
        .then((c) => {
          for (const [i, rows] of c.f) this.frames.set(i, rows);
          this.loaded.set(k, performance.now());
          this.evict();
          this.onLoad();
        })
        .catch(() => {})
        .finally(() => this.pending.delete(k));
      this.pending.set(k, p);
    }
    return p;
  }

  private evict(max = 8) {
    if (this.loaded.size <= max) return;
    const old = [...this.loaded.entries()].sort((a, b) => a[1] - b[1]).slice(0, this.loaded.size - max);
    for (const [k] of old) {
      this.loaded.delete(k);
      const f0 = k * this.idx.chunk_frames;
      for (let i = f0; i < f0 + this.idx.chunk_frames; i++) this.frames.delete(i);
    }
  }

  rows(frame: number): Row[] {
    return this.frames.get(frame) ?? [];
  }

  /** Bottom-centre points of each track over the last `n` frames (for traces). */
  traces(frame: number, n: number): Map<number, [number, number][]> {
    const out = new Map<number, [number, number][]>();
    for (const r of this.rows(frame)) out.set(r[0], []);
    if (!out.size) return out;
    for (let i = frame - n; i <= frame; i++) {
      for (const r of this.frames.get(i) ?? []) {
        const pts = out.get(r[0]);
        if (pts) pts.push([(r[2] + r[4]) / 2, r[5]]);
      }
    }
    return out;
  }

  /** Speed samples of one track from the loaded chunks: [t, km/h]. */
  speedSeries(tid: number): [number, number][] {
    const out: [number, number][] = [];
    const keys = [...this.frames.keys()].sort((a, b) => a - b);
    for (const i of keys) {
      const r = this.frames.get(i)!.find((x) => x[0] === tid);
      if (r && r[6] >= 0) out.push([i / this.idx.fps, r[6] / 10]);
    }
    return out;
  }

  /** Line totals from all crossings up to video time t. */
  countsAt(t: number): Counts {
    const cr = this.tl.crossings;
    let lo = 0, hi = cr.length;                    // first crossing with time > t
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (cr[m][0] <= t) lo = m + 1;
      else hi = m;
    }
    if (this.countCache?.k === lo) return this.countCache.v;
    const v: Counts = {};
    for (let i = 0; i < lo; i++) {
      const [, line, dir, cls] = cr[i];
      const l = (v[line] ??= { in: {}, out: {} });
      l[dir][cls] = (l[dir][cls] ?? 0) + 1;
    }
    this.countCache = { k: lo, v };
    return v;
  }

  /** Day or night at time t (from the day/night events). */
  stateAt(t: number): string {
    let s: string | null = null;
    for (const e of this.tl.events) {
      if (e[1] !== "daynight") continue;
      if (e[0] <= t + 1e-6 || s === null) s = e[4].state;
      if (e[0] > t) break;
    }
    return s ?? "day";
  }
}

export type Counts = Record<string, { in: Record<string, number>; out: Record<string, number> }>;
