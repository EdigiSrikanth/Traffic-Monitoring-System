// Canvas overlay: the browser-side replacement of core/annotate.py. Everything is drawn in
// video pixel coordinates; `u` = video pixels per UI unit, so text stays the same apparent
// size on any screen (viewer: 1 unit = 1 CSS px) and in the exported file.
import { classColor, STATUS, ZONE_COLORS } from "../colors";
import { Counts, F_OVER, OverlayStore, Row } from "./loader";

export interface Layers {
  boxes: boolean; labels: boolean; speed: boolean; traces: boolean; lines: boolean; zones: boolean; panel: boolean;
  hidden: string[]; overOnly: boolean;
}
export const DEFAULT_LAYERS: Layers = {
  boxes: true, labels: true, speed: true, traces: true, lines: true, zones: true, panel: true, hidden: [], overOnly: false,
};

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
}

export function visibleRows(store: OverlayStore, frame: number, layers: Layers): Row[] {
  const cls = store.idx.classes;
  return store.rows(frame).filter((r) => !layers.hidden.includes(cls[r[1]]) && (!layers.overOnly || r[7] & F_OVER));
}

export function drawOverlay({ ctx, store, frame, t, u, layers, selected, pu = u }: DrawArgs) {
  const idx = store.idx;
  const cls = idx.classes;
  const rows = visibleRows(store, frame, layers);
  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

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

  if (layers.traces) {
    const tr = store.traces(frame, Math.round(idx.fps * 2));
    for (const r of rows) {
      const pts = tr.get(r[0]);
      if (!pts || pts.length < 2) continue;
      ctx.strokeStyle = r[7] & F_OVER ? RED : classColor(cls[r[1]]);
      ctx.lineWidth = 2 * u;
      for (let i = 1; i < pts.length; i++) {      // fades out towards the tail
        ctx.globalAlpha = 0.15 + 0.75 * (i / pts.length);
        ctx.beginPath();
        ctx.moveTo(pts[i - 1][0], pts[i - 1][1]);
        ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
  }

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
  if (layers.lines) lineBadges(ctx, store, store.countsAt(t), u);
  if (layers.panel) panel(ctx, store, rows, t, pu);
  ctx.restore();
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
    const txt = speed && r[6] >= 0 ? `${name} ${Math.round(r[6] / 10)} km/h` : `${name} #${r[0]}`;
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
