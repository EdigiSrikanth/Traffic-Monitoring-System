// Canvas overlay: the browser-side replacement of core/annotate.py. Everything is drawn in
// video pixel coordinates; `u` = video pixels per UI unit, so text stays the same apparent
// size on any screen (viewer: 1 unit = 1 CSS px) and in the exported file.
import { classColor, STATUS, ZONE_COLORS } from "../colors";
import { Counts, F_OVER, OverlayStore, Row, TlEvent } from "./loader";
import { DEFAULT_SECTIONS_OPTS, Epoch, placeBadge, SectionsOpts } from "./sections";
import { bandColor, ColorBy, DEFAULT_SCALE, HEAT_HEX, HEAT_RGB, legendItems } from "./heatScale";
import { HeatStyle } from "./heat";

export interface Layers {
  boxes: boolean; labels: boolean; speed: boolean; traces: boolean; lines: boolean; zones: boolean; panel: boolean;
  jams: boolean;
  /** live Road density fill (coverage + speed, changes during playback) */
  sections: boolean; sectionsOpts: SectionsOpts;
  /** whole-clip Heatmap; colour mode shared with the trails and the legend (null: the file's default) */
  heat: boolean; heatOpacity: number; colorBy: ColorBy | null;
  /** trail length (s) and pedestrian trails */
  trailS: number; pedTrails: boolean;
  /** flow line + count badge of each traffic direction */
  paths: boolean;
  hidden: string[]; overOnly: boolean;
  /** heatmap look: structured hexagons (default) or the smooth map */
  heatStyle: HeatStyle;
  /** Presentation: status bar (location, time, status, vehicles, average speed) instead of the info card */
  banner: boolean;
  /** the view preset in use; "custom" once a layer is changed by hand in the Layers menu */
  view: ViewName | "custom";
  /** hand-drawn lanes (own colours) and their density fill */
  lanes: boolean; laneFill: boolean;
  /** layout version of the saved settings */
  v?: number;
}
export const LAYERS_VERSION = 5;

/** The three views of the player: one click gives a clean, readable picture; the Layers menu
 *  changes single layers. Flow uses your drawn lanes when there are any, else the automatic
 *  flow arrows. Density is the whole-video density heatmap. */
export type ViewName = "traffic" | "flow" | "density";
export const VIEW_ORDER: ViewName[] = ["traffic", "flow", "density"];
type Spatial = Pick<Layers, "boxes" | "labels" | "speed" | "traces" | "lines" | "zones" | "panel" | "jams" |
  "paths" | "lanes" | "laneFill" | "heat" | "sections">;
export function viewLayers(v: ViewName, hasLanes: boolean): Spatial {
  const off: Spatial = { boxes: false, labels: false, speed: false, traces: false, lines: false, zones: false, panel: false,
    jams: false, paths: false, lanes: false, laneFill: false, heat: false, sections: false };
  if (v === "traffic") return { ...off, boxes: true, labels: true, speed: true, traces: true, lines: true, zones: true, jams: true, panel: true };
  if (v === "flow") return { ...off, boxes: true, traces: true, paths: !hasLanes, lanes: hasLanes };
  return { ...off, boxes: true, heat: true, jams: true };
}
/** Switch to a view (Presentation keeps its status bar and hides the info card). */
export function applyView(l: Layers, v: ViewName, hasLanes: boolean): Layers {
  const p = viewLayers(v, hasLanes);
  return { ...l, ...p, panel: p.panel && !l.banner, view: v };
}

export const DEFAULT_LAYERS: Layers = {
  ...viewLayers("traffic", false), sectionsOpts: DEFAULT_SECTIONS_OPTS, heatOpacity: 0.85, colorBy: null,
  trailS: 3, pedTrails: false, hidden: [], overOnly: false, heatStyle: "cells", banner: false, view: "traffic",
  v: LAYERS_VERSION,
};

/** The colour mode in use: the user's choice, else the heatmap file's default; Speed needs speeds. */
export function colorMode(store: OverlayStore, layers: Layers): ColorBy {
  const h = store.heat?.head;
  void layers; void h;
  return "density";                       // heatmaps are density only (the speed heatmap was removed)
}

export const LEVEL_COLORS: Record<string, string> = { LOW: "#fab219", MEDIUM: "#ec835a", HIGH: "#d03b3b" };

export interface ActiveJam { id: number; level: string; vehicles: number; polygon: number[][]; start: number }

/** Jams going on at time t: the latest level event of each, until its cleared event. */
export function activeJams(events: TlEvent[], t: number): ActiveJam[] {
  const jams = new Map<number, ActiveJam | null>();
  for (const e of events) {                       // sorted by time
    if (e[0] > t) break;
    const p = e[4] ?? {};
    if (p.jam_id == null) continue;
    if (e[1] === "congestion")
      jams.set(p.jam_id, { id: p.jam_id, level: p.level, vehicles: p.vehicles, polygon: p.polygon,
                           start: e[0] - (p.duration_s ?? 0) });
    else if (e[1] === "congestion_cleared") jams.set(p.jam_id, null);
  }
  return [...jams.values()].filter((j): j is ActiveJam => !!j && Array.isArray(j.polygon) && j.polygon.length > 2);
}

const RED = STATUS.critical;
const FONT = "Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
const SHORT: Record<string, string> = { motorcycle: "moto", auto_rickshaw: "auto", bicycle: "cycle", person: "ped" };

/** Unit 'in' direction of a count line (same maths as core/annotate.in_normal). */
function inNormal(p1: number[], p2: number[]): [number, number] {
  const dx = p2[0] - p1[0], dy = p2[1] - p1[1];
  const n = Math.hypot(dx, dy) || 1;
  return [dy / n, -dx / n];
}

const font = (px: number, bold = false) => `${bold ? 600 : 400} ${px}px ${FONT}`;

export interface DrawArgs {
  ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
  store: OverlayStore;
  frame: number;
  t: number;
  u: number;
  layers: Layers;
  selected?: number | null;
  /** UI units for the info card (defaults to u): smaller when the video is shown small. */
  pu?: number;
  /** "Road density" area picked by a click: the others are dimmed. */
  selectedSection?: string | null;
  /** location shown in the Demo view banner (the camera's name) */
  title?: string;
}

export function visibleRows(store: OverlayStore, frame: number, layers: Layers): Row[] {
  const cls = store.idx.classes;
  return store.rows(frame).filter((r) => !layers.hidden.includes(cls[r[1]]) && (!layers.overOnly || r[7] & F_OVER));
}

export function drawOverlay({ ctx, store, frame, t, u, layers, selected, pu = u, selectedSection = null, title = "" }: DrawArgs) {
  const idx = store.idx;
  const cls = idx.classes;
  const rows = visibleRows(store, frame, layers);
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  const mode = colorMode(store, layers);
  let heatShown = false;
  if (layers.heat && store.heat)
    heatShown = store.heat.draw(ctx, t, mode, layers.heatOpacity ?? 0.85, layers.heatStyle === "smooth" ? "smooth" : "cells", idx.width / 1920);

  if (layers.zones)
    for (const z of idx.zones) {
      ctx.beginPath();
      z.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = (ZONE_COLORS[z.kind] ?? ZONE_COLORS.generic) + "14";
      ctx.fill();
      ctx.strokeStyle = (ZONE_COLORS[z.kind] ?? ZONE_COLORS.generic) + "cc";
      ctx.lineWidth = 1.5 * u;
      ctx.setLineDash([6 * u, 4 * u]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

  // live road density (coverage + speed) and the per-direction data the Paths badges use
  const dens = layers.sections || layers.paths ? sectionsData(store, frame, t, layers) : null;
  if (dens && layers.sections) sectionsFill(ctx, store, dens, t, u, layers, selectedSection);

  if (layers.lanes ?? true) drawLanes(ctx, store, t, u, layers);

  if (layers.jams ?? true)
    for (const j of activeJams(store.tl.events, t)) {
      const col = LEVEL_COLORS[j.level] ?? RED;
      ctx.beginPath();
      j.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = col + "2e";
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 3 * u;
      ctx.stroke();
      const txt = `CONGESTION ${j.level} · ${j.vehicles} veh · ${Math.max(0, Math.round(t - j.start))} s`;
      ctx.font = font(12 * u, true);
      const tw = ctx.measureText(txt).width + 16 * u, th = 22 * u;
      const xs = j.polygon.map((p) => p[0]), ys = j.polygon.map((p) => p[1]);
      const x = Math.max(0, Math.min(Math.min(...xs), idx.width - tw)), y = Math.max(0, Math.min(...ys) - th - 4 * u);
      pill(ctx, x, y, tw, th, th / 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, x + 8 * u, y + th / 2 + 0.5 * u);
    }

  if (layers.lines)
    for (const l of idx.lines) {
      const [p1, p2] = l.points;
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = "rgba(10,10,10,.75)";
      ctx.lineWidth = 6 * u;
      ctx.stroke();
      ctx.strokeStyle = "#f5f5f5";
      ctx.lineWidth = 2.5 * u;
      ctx.stroke();
      const [nx, ny] = inNormal(p1, p2);
      const mx = (p1[0] + p2[0]) / 2, my = (p1[1] + p2[1]) / 2;
      arrow(ctx, mx, my, mx + nx * 30 * u, my + ny * 30 * u, STATUS.good, 2.5 * u);
    }

  if (dens && layers.paths) flowLines(ctx, dens.ep, u, selectedSection);
  if (layers.traces) drawTrails(ctx, store, frame, t, u, rows, layers, mode);

  if (layers.boxes)
    for (const r of rows) {
      const over = r[7] & F_OVER;
      const col = over ? RED : classColor(cls[r[1]]);
      const w = r[4] - r[2], h = r[5] - r[3];
      if (r[0] === selected) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 5 * u;
        ctx.strokeRect(r[2], r[3], w, h);
      }
      ctx.strokeStyle = col;
      ctx.lineWidth = (over ? 3 : 1.75) * u;
      ctx.strokeRect(r[2], r[3], w, h);
    }

  if (layers.labels) drawLabels(ctx, rows, cls, u, layers.speed, selected ?? null, idx.width, idx.height);
  if (dens && layers.paths) sectionBadges(ctx, store, dens, t, u, layers, selectedSection);
  if (layers.lanes ?? true) laneBadges(ctx, store, t, u, layers);
  if (layers.lines) lineBadges(ctx, store, store.countsAt(t), u);
  if (layers.heat && store.heat && !heatShown && store.heat.head.epochs.length && !store.heat.epochAt(t))
    note(ctx, "Heatmap paused: camera moving", pu, idx.height);
  if (heatShown) legend(ctx, store, mode, pu, idx.height);     // the colour key belongs to the heatmap
  if (layers.banner) banner(ctx, store, rows, t, pu, title, idx.width);
  if (layers.panel) panel(ctx, store, rows, t, pu);
  ctx.restore();
}

const STATUS_CHIP: Record<string, [string, number]> = { "": ["Free flowing", 0], LOW: ["Slow", 1], MEDIUM: ["Congested", 2], HIGH: ["Congested", 2] };

/** Demo view top bar (as services/render.draw_banner): location, time, status, vehicles, speed. */
function banner(ctx: DrawArgs["ctx"], store: OverlayStore, rows: Row[], t: number, u: number, title: string, W: number) {
  const idx = store.idx, cls = idx.classes;
  const order: Record<string, number> = { LOW: 1, MEDIUM: 2, HIGH: 3 };
  const level = activeJams(store.tl.events, t).reduce((a, j) => ((order[j.level] ?? 0) > (order[a] ?? 0) ? j.level : a), "");
  const [label, b] = STATUS_CHIP[level] ?? STATUS_CHIP.HIGH;
  const vehicles = store.tl.vehicles.filter((v) => v[1] !== "person" && v[4] <= t).length;
  const moving = rows.filter((r) => cls[r[1]] !== "person" && r[6] >= 30).map((r) => r[6] / 10);
  const avg = moving.length ? moving.reduce((a, x) => a + x, 0) / moving.length : null;
  const base = new Date(idx.base_time);
  const when = new Date(base.getTime() + t * 1000).toLocaleString(undefined, {
    day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const parts: [string | null, boolean][] = [[title || idx.camera_id, true], [when, false], [null, true],
    [`${vehicles} vehicles`, true], [avg != null ? `avg ${Math.round(avg)} km/h` : "avg – km/h", true]];
  const pad = 14 * u, gap = 18 * u, h = 44 * u;
  const fb = font(15 * u, true), ft = font(13.5 * u);
  ctx.font = fb;
  const chipW = ctx.measureText(label).width + 30 * u;
  let w = 2 * pad + gap * (parts.length - 1);
  for (const [txt, bold] of parts) { ctx.font = bold ? fb : ft; w += txt == null ? chipW : ctx.measureText(txt).width; }
  let x = Math.max(0, (W - w) / 2);
  const y = 14 * u;
  pill(ctx, x, y, w, h, 12 * u);
  ctx.fillStyle = "rgba(14,14,13,.88)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,.18)";
  ctx.lineWidth = 1 * u;
  ctx.stroke();
  ctx.textBaseline = "middle";
  x += pad;
  for (const [txt, bold] of parts) {
    if (txt == null) {
      const ch = 28 * u;
      pill(ctx, x, y + (h - ch) / 2, chipW, ch, ch / 2);
      ctx.fillStyle = `rgb(${HEAT_RGB[b].join(",")})`;
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = fb;
      ctx.textAlign = "center";
      ctx.fillText(label, x + chipW / 2, y + h / 2 + 0.5 * u);
      ctx.textAlign = "left";
      x += chipW + gap;
      continue;
    }
    ctx.font = bold ? fb : ft;
    ctx.fillStyle = bold ? "#f0efec" : "#c8c7c2";
    ctx.fillText(txt, x, y + h / 2 + 0.5 * u);
    x += ctx.measureText(txt).width + gap;
  }
}

const hiddenIdx = (store: OverlayStore, layers: Layers) =>
  new Set(store.idx.classes.flatMap((c, i) => (layers.hidden.includes(c) ? [i] : [])));

type Dens = { ep: Epoch; now: Int32Array<ArrayBufferLike>; st: import("./sections").WinStats };

/** Measure the direction areas for this frame (the window only when the live fill is shown). */
function sectionsData(store: OverlayStore, frame: number, t: number, layers: Layers): Dens | null {
  const m = store.sections;
  const ep = m?.epochAt(t);
  if (!m || !ep || !ep.raw.sections.length) return null;
  const o = { ...DEFAULT_SECTIONS_OPTS, ...layers.sectionsOpts };
  const st = m.windowStats(ep, (f) => store.rows(f), frame, store.idx.fps, layers.sections ? o.window : 0,
    hiddenIdx(store, layers));
  m.last = { ep, occ: st.occ, now: st.now, kmh: st.kmh, t };
  return { ep, now: st.now, st };
}

/** Live Road density: fill every stretch with its coverage + speed colour (see overlay/sections.ts). */
function sectionsFill(ctx: DrawArgs["ctx"], store: OverlayStore, d: Dens, t: number, u: number,
                      layers: Layers, picked: string | null) {
  const m = store.sections!, ep = d.ep;
  const o = { ...DEFAULT_SECTIONS_OPTS, ...layers.sectionsOpts };
  const cols = m.colours(t, d.st, ep.paths.keys());
  ep.raw.sections.forEach((s) => {
    const dim = picked != null && s.id !== picked;
    for (const sl of s.slices) {
      const p = ep.paths.get(sl.id), c = cols.get(sl.id);
      if (!p || !c) continue;
      ctx.fillStyle = `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${o.opacity * (dim ? 0.35 : 1)})`;
      ctx.fill(p);
    }
    if (picked === s.id) {
      ctx.strokeStyle = "rgba(255,255,255,.7)";
      ctx.lineWidth = 2 * u;
      for (const sl of s.slices) { const p = ep.paths.get(sl.id); if (p) ctx.stroke(p); }
    }
  });
}

/** Hand-drawn lanes: own colour (outline, light fill, direction chevrons); with "Lane density"
 *  the fill shows the lane's occupancy band at this second instead (green / yellow / red). */
const rgba = (hex: string, a: number) => {
  const h = hex.length === 4 ? hex.replace(/^#(.)(.)(.)$/, "#$1$1$2$2$3$3") : hex;
  return `rgba(${parseInt(h.slice(1, 3), 16)},${parseInt(h.slice(3, 5), 16)},${parseInt(h.slice(5, 7), 16)},${a})`;
};
const LANE_FLOW_PX_S = 90;           // speed of the moving flow dashes, in video px per second (x u)

/** Lanes, DataFromSky-style: a soft translucent ribbon (the lane's colour, or its busyness right
 *  now with "Lane busyness"), a glowing centre line with flow dashes moving the way traffic goes,
 *  and one arrowhead at the end. Mirrored by services/render.py LanesLayer. */
function drawLanes(ctx: DrawArgs["ctx"], store: OverlayStore, t: number, u: number, layers: Layers) {
  const m = store.lanes;
  if (!m) return;
  for (const l of m.data.lanes) {                       // ribbons first, so centre lines stay on top
    const v = m.at(l.id, t);
    const fill = layers.laneFill && v ? HEAT_HEX[m.band(v.occ)] : l.color;
    const p = m.path(l);
    ctx.fillStyle = rgba(fill, layers.laneFill ? 0.34 : 0.26);
    ctx.fill(p);
    ctx.strokeStyle = rgba(fill, 0.55);
    ctx.lineWidth = 1.2 * u;
    ctx.stroke(p);
  }
  for (const l of m.data.lanes) {
    const c = l.centre;
    if (c.length < 3) continue;
    const line = c.slice(1, -1);
    const trace = () => { ctx.beginPath(); line.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); };
    ctx.save();
    ctx.shadowColor = l.color;
    ctx.shadowBlur = 8 * u;
    trace();
    ctx.strokeStyle = rgba(l.color, 0.95);
    ctx.lineWidth = 3 * u;
    ctx.stroke();
    ctx.restore();
    trace();                                            // flow dashes moving along the lane
    ctx.setLineDash([6 * u, 22 * u]);
    ctx.lineDashOffset = -((t * LANE_FLOW_PX_S * u) % (28 * u));
    ctx.strokeStyle = "rgba(255,255,255,.85)";
    ctx.lineWidth = 2.2 * u;
    ctx.stroke();
    ctx.setLineDash([]);
    const [x1, y1] = line[line.length - 1], [x0, y0] = line[line.length - 3];   // arrowhead
    const a = Math.atan2(y1 - y0, x1 - x0), L = 16 * u, W = 9 * u;
    ctx.beginPath();
    ctx.moveTo(x1 + Math.cos(a) * L * 0.6, y1 + Math.sin(a) * L * 0.6);
    ctx.lineTo(x1 - Math.cos(a) * L * 0.4 - Math.sin(a) * W, y1 - Math.sin(a) * L * 0.4 + Math.cos(a) * W);
    ctx.lineTo(x1 - Math.cos(a) * L * 0.4 + Math.sin(a) * W, y1 - Math.sin(a) * L * 0.4 - Math.cos(a) * W);
    ctx.closePath();
    ctx.fillStyle = l.color;
    ctx.fill();
    ctx.strokeStyle = "rgba(0,0,0,.35)";
    ctx.lineWidth = 1 * u;
    ctx.stroke();
  }
}

/** Lane labels: a solid pill in the lane's colour with a green / yellow / red dot (how busy the
 *  lane is right now), its name and its vehicles so far, placed along the centre line where it
 *  does not cover another label. */
function laneBadges(ctx: DrawArgs["ctx"], store: OverlayStore, t: number, u: number, layers: Layers) {
  const m = store.lanes;
  if (!m) return;
  const hidden = hiddenIdx(store, layers);
  const placed: [number, number, number, number][] = [];
  for (const l of m.data.lanes) {
    const n = m.countAt(l.id, t, hidden);
    const v = m.at(l.id, t);
    const busy = !!v;                                  // the dot: how busy the lane is right now
    const txt = `${l.name} · ${n} veh`;
    ctx.font = font(12.5 * u, true);
    const h = 22 * u, pad = 9 * u, dot = busy ? 10 * u : 0, gap = busy ? 6 * u : 0;
    const w = ctx.measureText(txt).width + 2 * pad + dot + gap;
    const [bx, by] = placeBadge(l.centre.slice(2, -2) as [number, number][], w, h, placed);
    const x = Math.max(0, Math.min(bx, store.idx.width - w));
    const y = Math.max(0, Math.min(by, store.idx.height - h));
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.45)";
    ctx.shadowBlur = 6 * u;
    pill(ctx, x, y, w, h, 5 * u);
    ctx.fillStyle = l.color;
    ctx.fill();
    ctx.restore();
    if (busy) {
      ctx.beginPath();
      ctx.arc(x + pad + dot / 2, y + h / 2, dot / 2, 0, Math.PI * 2);
      ctx.fillStyle = HEAT_HEX[m.band(v!.occ)];
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5 * u;
      ctx.stroke();
    }
    ctx.fillStyle = textOn(l.color);
    ctx.textBaseline = "middle";
    ctx.fillText(txt, x + pad + dot + gap, y + h / 2 + 0.5 * u);
  }
}

/** Black or white text, whichever reads better on a colour. */
function textOn(hex: string): string {
  const h = hex.length === 4 ? hex.replace(/^#(.)(.)(.)$/, "#$1$1$2$2$3$3") : hex;
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 ? "#111110" : "#ffffff";
}

/** Main traffic directions as smooth tapered arrows (white, soft shadow); older files without
 *  arrows: the faint centre line of each direction. */
function flowLines(ctx: DrawArgs["ctx"], ep: Epoch, u: number, picked: string | null) {
  const secs = ep.raw.sections;
  if (secs.some((s) => "major" in s)) {
    const off = Math.max(2, 3 * u);
    for (const pass of [0, 1, 2])
      for (const s of secs) {
        if (!s.major || !s.arrow) continue;
        const p = new Path2D();
        s.arrow.forEach(([x, y], i) => (i ? p.lineTo(x + (pass ? 0 : off), y + (pass ? 0 : off)) : p.moveTo(x + (pass ? 0 : off), y + (pass ? 0 : off))));
        p.closePath();
        ctx.globalAlpha = picked != null && picked !== s.id ? 0.4 : 1;
        if (pass === 0) { ctx.fillStyle = "rgba(0,0,0,.35)"; ctx.fill(p); }
        else if (pass === 1) { ctx.fillStyle = "rgba(250,250,250,.85)"; ctx.fill(p); }
        else { ctx.strokeStyle = "rgba(120,120,120,.9)"; ctx.lineWidth = 1 * u; ctx.stroke(p); }
      }
    ctx.globalAlpha = 1;
    return;
  }
  for (const pass of [0, 1])
    for (const s of ep.raw.sections) {
      const f = s.flow;
      if (!f || f.length < 2) continue;
      ctx.globalAlpha = picked != null && picked !== s.id ? 0.4 : 1;
      ctx.beginPath();
      f.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.strokeStyle = pass ? "rgba(255,255,255,.55)" : "rgba(0,0,0,.35)";
      ctx.lineWidth = (pass ? 2 : 3.5) * u;
      ctx.stroke();
      if (pass) {
        const b = f[f.length - 1], a = f[Math.max(0, f.length - 3)];
        const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), hl = 11 * u;
        ctx.beginPath();
        ctx.moveTo(b[0], b[1]);
        ctx.lineTo(b[0] - hl * Math.cos(ang - 0.45), b[1] - hl * Math.sin(ang - 0.45));
        ctx.lineTo(b[0] - hl * Math.cos(ang + 0.45), b[1] - hl * Math.sin(ang + 0.45));
        ctx.closePath();
        ctx.fillStyle = "rgba(255,255,255,.75)";
        ctx.fill();
      }
    }
  ctx.globalAlpha = 1;
}

/** Smooth trails (5-point moving average, quadratic curves), each piece coloured by the current
 *  mode with the three colours; older points fade. */
function drawTrails(ctx: DrawArgs["ctx"], store: OverlayStore, frame: number, t: number, u: number, rows: Row[],
                    layers: Layers, mode: ColorBy) {
  const idx = store.idx, cls = idx.classes;
  const n = Math.max(2, Math.round((layers.trailS ?? 3) * idx.fps));
  const tr = store.trailPts(frame, n);
  const heat = store.heat, he = heat?.epochAt(t) ?? null, sc = heat?.scale ?? DEFAULT_SCALE;
  const lw = Math.max(2, idx.width / u / 640) * u;
  for (const r of rows) {
    const isPed = cls[r[1]] === "person";
    if (isPed && !layers.pedTrails) continue;
    const raw = (tr.get(r[0]) ?? []).filter((p) => !p.edge);
    if (raw.length < 3) continue;
    const P = raw.map((_, i) => {                         // centred moving average, fewer at the ends
      const k = Math.min(2, i, raw.length - 1 - i);
      let x = 0, y = 0;
      for (let j = i - k; j <= i + k; j++) { x += raw[j].x; y += raw[j].y; }
      return [x / (2 * k + 1), y / (2 * k + 1)] as [number, number];
    });
    let v = raw.map((p) => p.kmh);                        // fill speed gaps from the neighbours
    const ok = v.map(Number.isFinite);
    if (ok.some(Boolean)) {
      let last = v[ok.indexOf(true)];
      v = v.map((x) => (Number.isFinite(x) ? (last = x) : last));
    }
    const col = P.map(([x, y], i) => {
      if (isPed) return "150,150,150";
      const b = mode === "speed" ? bandColor("speed", v[i], sc)
        : he && heat ? bandColor("density", heat.valueAt(he, "density", x, y), sc) : -1;
      return b < 0 ? "150,150,150" : HEAT_RGB[b].join(",");
    });
    const mid = (i: number) => [(P[i][0] + P[i + 1][0]) / 2, (P[i][1] + P[i + 1][1]) / 2];
    ctx.beginPath();                                      // dark underlay, whole trail
    ctx.moveTo(P[0][0], P[0][1]);
    for (let i = 1; i < P.length - 1; i++) { const m2 = mid(i); ctx.quadraticCurveTo(P[i][0], P[i][1], m2[0], m2[1]); }
    ctx.lineTo(P[P.length - 1][0], P[P.length - 1][1]);
    ctx.strokeStyle = "rgba(0,0,0,.35)";
    ctx.lineWidth = lw + 2 * u;
    ctx.stroke();
    ctx.lineWidth = lw;
    for (let i = 1; i < P.length; i++) {                  // coloured pieces, fading towards the tail
      const a = i === 1 ? P[0] : mid(i - 1);
      const end = i === P.length - 1 ? P[i] : mid(i);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      if (i < P.length - 1) ctx.quadraticCurveTo(P[i][0], P[i][1], end[0], end[1]);
      else ctx.lineTo(end[0], end[1]);
      ctx.strokeStyle = `rgba(${col[i]},${0.35 + 0.65 * (i / (P.length - 1))})`;
      ctx.stroke();
    }
  }
}

/** Three colour chips, bottom left, with the real band edges (as services/render.draw_legend). */
function legend(ctx: DrawArgs["ctx"], store: OverlayStore, mode: ColorBy, u: number, H: number) {
  const { title, items } = legendItems(mode, store.heat?.scale ?? DEFAULT_SCALE);
  const pad = 10 * u, chip = 14 * u, gap = 8 * u, lh = 22 * u;
  ctx.font = font(13 * u, true);
  let w = ctx.measureText(title).width;
  ctx.font = font(12 * u);
  for (const it of items) w = Math.max(w, ctx.measureText(it).width + chip + gap);
  w += 2 * pad;
  const h = 2 * pad + 4 * lh, x = 16 * u, y = H - h - 16 * u;
  pill(ctx, x, y, w, h, 8 * u);
  ctx.fillStyle = "rgba(16,16,15,.84)";
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,.2)";
  ctx.lineWidth = 1 * u;
  ctx.stroke();
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#f0efec";
  ctx.font = font(13 * u, true);
  ctx.fillText(title, x + pad, y + pad + lh / 2);
  ctx.font = font(12 * u);
  items.forEach((it, i) => {
    const cy = y + pad + lh * (i + 1) + lh / 2;
    const r = chip / 2, hx = x + pad + r;                // hexagon swatch, as on the map
    ctx.beginPath();
    for (let k = 0; k < 6; k++) {
      const a = (k * Math.PI) / 3;
      k ? ctx.lineTo(hx + r * Math.cos(a), cy + r * Math.sin(a)) : ctx.moveTo(hx + r * Math.cos(a), cy + r * Math.sin(a));
    }
    ctx.closePath();
    ctx.fillStyle = `rgb(${HEAT_RGB[i].join(",")})`;
    ctx.fill();
    ctx.strokeStyle = `rgb(${HEAT_RGB[i].map((c) => Math.round(c * 0.6)).join(",")})`;
    ctx.lineWidth = 1 * u;
    ctx.stroke();
    ctx.fillStyle = "#e6e5e2";
    ctx.fillText(it, x + pad + chip + gap, cy + 0.5 * u);
  });
}

function note(ctx: DrawArgs["ctx"], txt: string, u: number, H: number) {
  ctx.font = font(12 * u, true);
  const w = ctx.measureText(txt).width + 20 * u, h = 24 * u, x = 16 * u, y = H - h - 16 * u;
  pill(ctx, x, y, w, h, h / 2);
  ctx.fillStyle = "rgba(16,16,15,.84)";
  ctx.fill();
  ctx.fillStyle = "#f0efec";
  ctx.textBaseline = "middle";
  ctx.fillText(txt, x + 10 * u, y + h / 2);
}

/** One count badge per direction, with an arrow showing the way traffic flows. */
function sectionBadges(ctx: DrawArgs["ctx"], store: OverlayStore, d: Dens, t: number,
                       u: number, layers: Layers, picked: string | null) {
  const placed: [number, number, number, number][] = [];
  const arrows = d.ep.raw.sections.some((s) => "major" in s);
  const m = store.sections!;
  const o = { ...DEFAULT_SECTIONS_OPTS, ...layers.sectionsOpts };
  if (o.badge === "off") return;
  const totals = m.totalsAt(d.ep, t, hiddenIdx(store, layers));
  d.ep.raw.sections.forEach((s, si) => {
    if (arrows && !s.major) return;                        // only the main directions
    const txt = o.badge === "total" ? (arrows ? `${totals[si]} vehicles` : `${totals[si]}`)
      : o.badge === "now" ? `${d.now[si]} now` : `${totals[si]} · ${d.now[si]} now`;
    ctx.font = font(12 * u, true);
    const h = 22 * u, pad = 8 * u, disc = s.arrow_deg != null ? h : 0;
    const w = ctx.measureText(txt).width + 2 * pad + disc;
    const line = s.arrow_line ?? s.flow;
    const [bx, by] = line && line.length > 1 ? placeBadge(line, w, h, placed)   // on its arrow / flow line
      : [s.badge[0] - w / 2, s.badge[1] - h / 2];
    const x = Math.max(0, Math.min(bx, store.idx.width - w));
    const y = Math.max(0, Math.min(by, store.idx.height - h));
    ctx.globalAlpha = picked != null && picked !== s.id ? 0.5 : 1;
    pill(ctx, x, y, w, h, h / 2);
    ctx.fillStyle = "rgba(20,20,19,.86)";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,.25)";
    ctx.lineWidth = 1 * u;
    ctx.stroke();
    if (s.arrow_deg != null) {                         // arrow in the direction of travel
      const a = (s.arrow_deg * Math.PI) / 180, cx = x + h / 2 + 2 * u, cy = y + h / 2, r = h * 0.3;
      arrow(ctx, cx - Math.cos(a) * r, cy - Math.sin(a) * r, cx + Math.cos(a) * r, cy + Math.sin(a) * r, "#f0efec", 1.6 * u);
    }
    ctx.fillStyle = "#f0efec";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, x + pad + disc, y + h / 2 + 0.5 * u);
    ctx.globalAlpha = 1;
  });
}

function arrow(ctx: DrawArgs["ctx"], x1: number, y1: number, x2: number, y2: number, col: string, lw: number) {
  const a = Math.atan2(y2 - y1, x2 - x1), hl = lw * 3.2;
  ctx.strokeStyle = col;
  ctx.fillStyle = col;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2 - Math.cos(a) * hl * 0.6, y2 - Math.sin(a) * hl * 0.6);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - hl * Math.cos(a - 0.45), y2 - hl * Math.sin(a - 0.45));
  ctx.lineTo(x2 - hl * Math.cos(a + 0.45), y2 - hl * Math.sin(a + 0.45));
  ctx.closePath();
  ctx.fill();
}

function pill(ctx: DrawArgs["ctx"], x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

/** Labels above each box, nudged to avoid overlaps (port of Annotator._labels). */
function drawLabels(ctx: DrawArgs["ctx"], rows: Row[], cls: string[], u: number, speed: boolean,
                    selected: number | null, W: number, H: number) {
  const placed: [number, number, number, number][] = [];
  const order = [...rows].sort((a, b) => b[5] - a[5]);    // nearest (lowest) vehicles first
  const fs = 11.5 * u, padX = 5 * u, padY = 2.5 * u, h = fs + 2 * padY + 1 * u;
  for (const r of order) {
    const over = r[7] & F_OVER;
    const c = cls[r[1]];
    const name = SHORT[c] ?? c;
    const txt = speed && r[6] >= 0 ? `${name} #${r[0]} · ${Math.round(r[6] / 10)} km/h` : `${name} #${r[0]}`;
    ctx.font = font(over ? fs * 1.08 : fs, true);
    const w = ctx.measureText(txt).width + 2 * padX;
    const x = Math.min(Math.max(r[2], 0), W - w);
    const cands = [r[3] - h - 2 * u, r[3] - 2 * h - 4 * u, r[5] + 2 * u, r[3] - 3 * h - 6 * u];
    let y: number | null = null;
    for (const cy of cands) {
      if (cy < 0 || cy + h > H) continue;
      if (placed.every((q) => x + w <= q[0] || x >= q[2] || cy + h <= q[1] || cy >= q[3])) {
        y = cy;
        break;
      }
    }
    if (y === null) y = Math.min(Math.max(cands[0], 0), H - h);
    placed.push([x, y, x + w, y + h]);
    pill(ctx, x, y, w, h, 5 * u);
    ctx.fillStyle = over ? RED : classColor(c);
    ctx.globalAlpha = 0.93;
    ctx.fill();
    ctx.globalAlpha = 1;
    if (r[0] === selected) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.5 * u;
      ctx.stroke();
    }
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, x + padX, y + h / 2 + 0.5 * u);
  }
}

function lineBadges(ctx: DrawArgs["ctx"], store: OverlayStore, counts: Counts, u: number) {
  for (const l of store.idx.lines) {
    const c = counts[l.id];
    const n = (d: "in" | "out") => Object.values(c?.[d] ?? {}).reduce((a, b) => a + b, 0);
    const txt = `${l.id}  ·  ${l.in_label} ${n("in")}  ·  ${l.out_label} ${n("out")}`;
    ctx.font = font(11 * u, true);
    const pad = 9 * u, h = 22 * u;
    const w = ctx.measureText(txt).width + 2 * pad;
    const x = Math.max(0, Math.min(l.points[0][0], l.points[1][0]));
    const y = Math.max(0, Math.min(l.points[0][1], l.points[1][1]) - h - 7 * u);
    pill(ctx, x, y, w, h, h / 2);
    ctx.fillStyle = "rgba(16,16,15,.84)";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,.22)";
    ctx.lineWidth = 1 * u;
    ctx.stroke();
    ctx.fillStyle = "#f0efec";
    ctx.textBaseline = "middle";
    ctx.fillText(txt, x + pad, y + h / 2 + 0.5 * u);
  }
}

/** Info card, top left (port of Annotator._panel). */
function panel(ctx: DrawArgs["ctx"], store: OverlayStore, rows: Row[], t: number, u: number) {
  const idx = store.idx;
  const cls = idx.classes;
  const veh = rows.filter((r) => cls[r[1]] !== "person");
  const moving = veh.filter((r) => r[6] >= 30).map((r) => r[6] / 10);
  const avg = moving.length ? moving.reduce((a, b) => a + b, 0) / moving.length : null;
  const over = veh.filter((r) => r[7] & F_OVER).length;
  const counts = store.countsAt(t);
  const night = store.stateAt(t) === "night";
  const clock = new Date(new Date(idx.base_time).getTime() + t * 1000)
    .toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const note = idx.speed_short || idx.speed_note || "";

  const W = 296 * u, pad = 13 * u, x0 = 12 * u, y0 = 12 * u;
  const rowH = 54 * u;
  ctx.font = font(9.5 * u);
  const noteLines = wrap(ctx, note, W - 2 * pad);
  const H = pad + 22 * u + 12 * u + 50 * u + 8 * u + (idx.lines.length ? 8 * u + idx.lines.length * rowH : 0)
    + noteLines.length * 13 * u + 4 * u + pad;

  ctx.save();
  ctx.translate(x0, y0);
  ctx.shadowColor = "rgba(0,0,0,.35)";
  ctx.shadowBlur = 14 * u;
  pill(ctx, 0, 0, W, H, 12 * u);
  ctx.fillStyle = "rgba(14,14,13,.80)";
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.strokeStyle = "rgba(255,255,255,.14)";
  ctx.lineWidth = 1 * u;
  ctx.stroke();
  ctx.textBaseline = "alphabetic";

  // header: state chip + clock
  let y = pad;
  const chip = night ? "NIGHT" : "DAY";
  const chipCol = night ? "#9085e9" : "#fab219";
  ctx.font = font(9.5 * u, true);
  const cw = ctx.measureText(chip).width + 26 * u;
  pill(ctx, pad, y, cw, 20 * u, 10 * u);
  ctx.fillStyle = chipCol + "30";
  ctx.fill();
  ctx.strokeStyle = chipCol + "a0";
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(pad + 10 * u, y + 10 * u, 3.2 * u, 0, Math.PI * 2);
  ctx.fillStyle = chipCol;
  ctx.fill();
  ctx.fillStyle = "#f0efec";
  ctx.textBaseline = "middle";
  ctx.fillText(chip, pad + 18 * u, y + 10.5 * u);
  ctx.font = font(12.5 * u, true);
  ctx.textAlign = "right";
  ctx.fillText(clock, W - pad, y + 10.5 * u);
  ctx.textAlign = "left";
  y += 22 * u + 12 * u;

  // KPIs
  const kpis: [string, string, string, string][] = [
    ["AVG SPEED", avg == null ? "–" : avg.toFixed(0), "km/h", "#f0efec"],
    ["ON SCREEN", String(veh.length), "", "#f0efec"],
    ["OVER LIMIT", String(over), idx.limit_kmh ? `> ${idx.limit_kmh.toFixed(0)}` : "", over ? RED : "#f0efec"],
  ];
  const colW = (W - 2 * pad) / 3;
  ctx.textBaseline = "top";
  kpis.forEach(([lab, val, unit, col], i) => {
    const x = pad + i * colW;
    ctx.font = font(9 * u, true);
    ctx.fillStyle = "#8f8e86";
    ctx.fillText(lab, x, y);
    ctx.font = font(24 * u, true);
    ctx.fillStyle = col;
    ctx.fillText(val, x, y + 14 * u);
    if (unit) {
      const vx = x + ctx.measureText(val).width + 4 * u;
      ctx.font = font(9.5 * u);
      ctx.fillStyle = "#c3c2b7";
      ctx.fillText(unit, vx, y + 29 * u);
    }
  });
  y += 50 * u + 8 * u;

  if (idx.lines.length) {
    ctx.fillStyle = "rgba(255,255,255,.12)";
    ctx.fillRect(pad, y, W - 2 * pad, 1 * u);
    y += 8 * u;
  }
  for (const l of idx.lines) {
    const c = counts[l.id] ?? { in: {}, out: {} };
    const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
    const nin = sum(c.in), nout = sum(c.out);
    ctx.font = font(12 * u, true);
    ctx.fillStyle = "#f0efec";
    ctx.fillText(l.id, pad, y);
    ctx.textAlign = "right";
    ctx.fillText(String(nin + nout), W - pad, y);
    ctx.textAlign = "left";
    ctx.font = font(9.5 * u);
    ctx.fillStyle = "#c3c2b7";
    ctx.fillText(`${l.in_label} ${nin}   ·   ${l.out_label} ${nout}`, pad, y + 16 * u);
    const by: Record<string, number> = {};
    for (const d of ["in", "out"] as const) for (const [k, v] of Object.entries(c[d])) by[k] = (by[k] ?? 0) + v;
    let x = pad;
    const cy = y + 37 * u;
    for (const [k, n] of Object.entries(by).sort((a, b) => b[1] - a[1])) {
      const txt = `${SHORT[k] ?? k} ${n}`;
      const tw = ctx.measureText(txt).width;
      if (x + tw + 12 * u > W - pad) break;
      ctx.beginPath();
      ctx.arc(x + 3.5 * u, cy, 3.5 * u, 0, Math.PI * 2);
      ctx.fillStyle = classColor(k);
      ctx.fill();
      ctx.fillStyle = "#f0efec";
      ctx.textBaseline = "middle";
      ctx.fillText(txt, x + 10 * u, cy + 0.5 * u);
      ctx.textBaseline = "top";
      x += tw + 22 * u;
    }
    y += rowH;
  }
  ctx.font = font(9.5 * u);
  ctx.fillStyle = "#8f8e86";
  noteLines.forEach((ln, i) => ctx.fillText(ln, pad, y + 2 * u + i * 13 * u));
  ctx.restore();
}

function wrap(ctx: DrawArgs["ctx"], text: string, width: number): string[] {
  const out: string[] = [];
  let cur = "";
  for (const w of text.split(/\s+/).filter(Boolean)) {
    const t = cur ? `${cur} ${w}` : w;
    if (ctx.measureText(t).width <= width || !cur) cur = t;
    else {
      out.push(cur);
      cur = w;
    }
  }
  return cur ? [...out, cur] : out;
}

/** Track id under a point (video pixels): the smallest box that contains it. */
export function hitTest(rows: Row[], x: number, y: number): number | null {
  let best: Row | null = null;
  for (const r of rows)
    if (x >= r[2] && x <= r[4] && y >= r[3] && y <= r[5])
      if (!best || (r[4] - r[2]) * (r[5] - r[3]) < (best[4] - best[2]) * (best[5] - best[3])) best = r;
  return best ? best[0] : null;
}
