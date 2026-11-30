// Traffic Command Briefing: daily / weekly / monthly reports of the drone patrol flights as an
// interactive 3D slide deck (services/reports.py -> /api/reports). Each period is compared with
// the one before, per place, so officers see where things improve or get worse.
//   ← / → or click a side slide to move · P: present (full screen, auto-advance) · Export: PDF
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import * as echarts from "echarts/core";
import type { EChartsOption } from "echarts";
import { BarChart, GaugeChart, HeatmapChart, LineChart, PieChart } from "echarts/charts";
import { CalendarComponent, GridComponent, LegendComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { api, errorText, withKey } from "../api";
import { classColor, sortClasses } from "../colors";
import { classLabel, DRONE_COLOR } from "../components/FlightMap";
import { DEFAULT_SCALE, HEAT_HEX } from "../overlay/heatScale";
import type { ColourBy, SceneData } from "../components/Scene3D";

const Scene3D = lazy(() => import("../components/Scene3D"));
echarts.use([BarChart, LineChart, PieChart, GaugeChart, HeatmapChart, GridComponent, TooltipComponent, LegendComponent,
  CalendarComponent, VisualMapComponent, CanvasRenderer]);

type Period = "day" | "week" | "month";
interface Kpi {
  flights: number; hours?: number; minutes?: number; vehicles?: number; persons?: number; veh_per_hour?: number | null;
  in_view_avg?: number | null; in_view_peak?: number | null; persons_in_view_avg?: number | null;
  speed_kmh?: number | null; density?: number | null; overspeed_share?: number | null; jams?: number;
  congestion_min?: number; congestion_share?: number | null; worst_level?: string | null;
  incidents?: Record<string, number>; incidents_total?: number; incidents_per_hour?: number | null; ped_alerts_per_hour?: number | null;
  classes?: Record<string, number>; health?: number | null; avg_start_hour?: number;
}
interface Place { key: string; name: string; city: string | null; lat: number | null; lon: number | null; flights: number }
interface Row extends Place { current: Kpi; previous: Kpi; delta: Record<string, number | null> }
interface Flight { id: string; name: string; local_time: string; date: string; hour: number; duration_s: number; location: string;
  in_view_avg: number | null; speed_kmh: number | null; health: number | null; jams: number; congestion_min: number }
interface Hotspot { t: number; level: string; vehicles: number; duration_s: number; snapshot: string | null; road: string | null;
  flight: string; flight_name: string; place: string | null }
interface Report {
  period: Period; tz: string; anchor: string; start: string; end: string; prev_start: string; prev_end: string;
  location: string; locations: Place[]; available_dates: string[];
  current: Kpi; previous: Kpi; delta: Record<string, number | null>;
  days: { date: string; flights: number; kpi: Kpi }[]; table: Row[]; flights: Flight[]; hotspots: Hotspot[];
  scene_location: string | null; scene: SceneData | null;
  calendar: Record<string, { flights: number; health: number | null }>;
  insights: { level: "bad" | "warn" | "good" | "info"; text: string }[]; generated: string; same_places: boolean;
}

const INC_NAME: Record<string, string> = { overspeed: "Overspeeding", wrong_way: "Wrong way", stopped: "Stopped vehicles",
  pedestrian_on_carriageway: "Pedestrians on road" };
const LEVEL_COL: Record<string, string> = { LOW: "#fab219", MEDIUM: "#f97316", HIGH: "#ef4444" };
const fmt = (v: number | null | undefined, d = 0) => (v == null || !Number.isFinite(v) ? "—" : v.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));
const pct = (v: number | null | undefined, d = 0) => (v == null ? "—" : `${(v * 100).toFixed(d)} %`);
const dlabel = (s: string) => new Date(s + "T00:00:00").toLocaleDateString(undefined, { day: "numeric", month: "short" });
const hhmm = (h: number | undefined) => h == null ? "—" : `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;

function periodTitle(r: Report) {
  const s = new Date(r.start + "T00:00:00"), e = new Date(r.end + "T00:00:00");
  if (r.period === "day") return s.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
  if (r.period === "month") return s.toLocaleDateString(undefined, { month: "long", year: "numeric" });
  const onejan = new Date(s.getFullYear(), 0, 1);
  const wk = Math.ceil(((s.getTime() - onejan.getTime()) / 86400000 + onejan.getDay() + 1) / 7);
  return `Week ${wk} · ${dlabel(r.start)} – ${e.toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}`;
}
const PREV = { day: "previous day", week: "previous week", month: "previous month" };

/** Animated number (counts up when it appears). */
function Counter({ value, digits = 0, suffix = "" }: { value: number | null | undefined; digits?: number; suffix?: string }) {
  const [v, setV] = useState(0);
  useEffect(() => {
    if (value == null || !Number.isFinite(value)) return;
    let raf = 0; const t0 = performance.now();
    const step = (t: number) => { const k = Math.min(1, (t - t0) / 1100); setV(value * (1 - Math.pow(1 - k, 3))); if (k < 1) raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [value]);
  return <>{value == null || !Number.isFinite(value) ? "—" : `${fmt(v, digits)}${suffix}`}</>;
}

/** Change vs the previous period; `goodUp`: whether a rise is good news. */
function Delta({ d, goodUp }: { d: number | null | undefined; goodUp: boolean }) {
  if (d == null) return <span className="delta na">new</span>;
  const good = d === 0 ? null : (d > 0) === goodUp;
  return <span className={`delta ${good == null ? "" : good ? "up" : "down"}`}>{d > 0 ? "▲" : d < 0 ? "▼" : "■"} {Math.abs(d).toFixed(0)} %</span>;
}

function EChart({ option, height = 320 }: { option: EChartsOption; height?: number }) {
  const el = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);
  useEffect(() => {
    if (!el.current) return;
    inst.current = echarts.init(el.current, undefined, { renderer: "canvas" });
    const ro = new ResizeObserver(() => inst.current?.resize());
    ro.observe(el.current);
    return () => { ro.disconnect(); inst.current?.dispose(); };
  }, []);
  useEffect(() => { inst.current?.setOption(option, true); }, [option]);
  return <div ref={el} style={{ width: "100%", height }} />;
}
const AX = { axisLine: { lineStyle: { color: "#1e3a5f" } }, axisTick: { show: false }, axisLabel: { color: "#7dd3fc", fontSize: 11 },
  splitLine: { lineStyle: { color: "#0f2540" } }, nameTextStyle: { color: "#7dd3fc" } };
const TIP = { backgroundColor: "rgba(3,7,18,.92)", borderColor: "#0e7490", textStyle: { color: "#e0f2fe" } };

function HealthRing({ value, prev }: { value: number | null | undefined; prev: number | null | undefined }) {
  const v = value ?? 0, r = 74, c = 2 * Math.PI * r;
  const col = v >= 70 ? HEAT_HEX[0] : v >= 50 ? HEAT_HEX[1] : HEAT_HEX[2];
  const [k, setK] = useState(0);
  useEffect(() => { const t = setTimeout(() => setK(1), 80); return () => clearTimeout(t); }, [value]);
  return (
    <div className="ring">
      <svg viewBox="0 0 180 180" width="190" height="190">
        <defs><filter id="glow"><feGaussianBlur stdDeviation="3.5" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter></defs>
        <circle cx="90" cy="90" r={r} fill="none" stroke="#0b2533" strokeWidth="12" />
        <circle cx="90" cy="90" r={r} fill="none" stroke={col} strokeWidth="12" strokeLinecap="round" filter="url(#glow)"
          strokeDasharray={c} strokeDashoffset={c * (1 - (k * v) / 100)} transform="rotate(-90 90 90)"
          style={{ transition: "stroke-dashoffset 1.6s cubic-bezier(.2,.8,.2,1)" }} />
      </svg>
      <div className="ring-val"><b style={{ color: col }}><Counter value={value} /></b><span>Traffic health</span>
        {prev != null && <small>was {fmt(prev)}</small>}</div>
    </div>
  );
}

// ------------------------------------------------------------------ slides
function Cover({ r }: { r: Report }) {
  const c = r.current, d = r.delta;
  const place = r.location === "all" ? `${r.table.length} place${r.table.length === 1 ? "" : "s"}` : r.locations.find((l) => l.key === r.location)?.name;
  const tiles: [string, React.ReactNode, React.ReactNode, string?][] = [
    ["Patrol flights", <Counter value={c.flights} />, <Delta d={d.flights} goodUp />, `${fmt(c.minutes)} min flown`],
    ["Vehicles in view (avg)", <Counter value={c.in_view_avg} digits={1} />, <Delta d={d.in_view_avg} goodUp={false} />, `peak ${fmt(c.in_view_peak)}`],
    ["Average speed", <Counter value={c.speed_kmh} digits={1} suffix=" km/h" />, <Delta d={d.speed_kmh} goodUp />],
    ["Time congested", <>{pct(c.congestion_share)}</>, <Delta d={d.congestion_share} goodUp={false} />, `${c.jams ?? 0} jams · worst ${c.worst_level ?? "—"}`],
    ["Vehicle incidents / hour", <Counter value={c.incidents_per_hour} digits={1} />, <Delta d={d.incidents_per_hour} goodUp={false} />, `${fmt(c.incidents_total)} overspeed · wrong way · stopped`],
    ["Road occupancy", <>{pct(c.density, 1)}</>, <Delta d={d.density} goodUp={false} />],
  ];
  return (
    <div className="slide-body cover">
      <div className="cover-head">
        <div className="eyebrow">TRAFFIC COMMAND BRIEFING · {r.period.toUpperCase()}LY</div>
        <h1 className="glow-title">{periodTitle(r)}</h1>
        <div className="cover-sub">{place} · compared with the {PREV[r.period]} ({dlabel(r.prev_start)}{r.period !== "day" ? ` – ${dlabel(r.prev_end)}` : ""})
          {!r.same_places && r.previous.flights > 0 && <span className="mixed"> · different places flown: changes mix places</span>}</div>
      </div>
      <div className="cover-grid">
        <HealthRing value={c.health} prev={r.previous.health} />
        <div className="kpis">
          {tiles.map(([k, v, dd, sub]) => (
            <div className="kpi" key={k}><span>{k}</span><b>{v}</b>{dd}{sub && <small>{sub}</small>}</div>
          ))}
        </div>
      </div>
    </div>
  );
}

function Landscape({ r }: { r: Report }) {
  const [by, setBy] = useState<ColourBy>("density");
  const [flows, setFlows] = useState(true);
  const [drone, setDrone] = useState(true);
  const place = r.locations.find((l) => l.key === r.scene_location)?.name;
  if (!r.scene) return <div className="slide-body center"><h2>3D traffic landscape</h2><p className="muted">No mapped traffic in this period.</p></div>;
  return (
    <div className="slide-body">
      <div className="slide-head">
        <h2>3D traffic landscape <small>{place}</small></h2>
        <div className="seg">
          {(["density", "speed", "volume"] as ColourBy[]).map((x) => <button key={x} className={by === x ? "on" : ""} onClick={() => setBy(x)}>{x[0].toUpperCase() + x.slice(1)}</button>)}
        </div>
        <label className="chk"><input type="checkbox" checked={flows} onChange={(e) => setFlows(e.target.checked)} /> Traffic routes</label>
        <label className="chk"><input type="checkbox" checked={drone} onChange={(e) => setDrone(e.target.checked)} /> Drone</label>
      </div>
      <Suspense fallback={<div className="scene3d" style={{ height: 470 }}><div className="scene3d-msg">Loading 3D…</div></div>}>
        <Scene3D data={r.scene} colourBy={by} showFlows={flows} showDrone={drone} height={560} />
      </Suspense>
      <div className="legend-row">
        <span>Column height = traffic · colour = {by === "density" ? "share of time occupied" : by === "speed" ? "average speed" : "vehicles"}</span>
        {by !== "volume" && HEAT_HEX.map((c, i) => <span key={c}><i style={{ background: c }} />{by === "density" ? ["light", "moderate", "heavy"][i] : ["free", "slow", "congested"][i]}</span>)}
        <span><i style={{ background: DRONE_COLOR }} />drone path</span>
        <span className="muted">drag to orbit · scroll to zoom · hover a column</span>
      </div>
    </div>
  );
}

function Trend({ r }: { r: Report }) {
  const byFlight = r.period === "day";
  const cats = byFlight ? r.flights.map((f) => hhmm(f.hour)) : r.days.map((d) => dlabel(d.date));
  const vol = byFlight ? r.flights.map((f) => f.in_view_avg) : r.days.map((d) => d.kpi.in_view_avg ?? null);
  const health = byFlight ? r.flights.map((f) => f.health) : r.days.map((d) => d.kpi.health ?? null);
  const speed = byFlight ? r.flights.map((f) => f.speed_kmh) : r.days.map((d) => d.kpi.speed_kmh ?? null);
  const option: EChartsOption = {
    animationDuration: 1400, tooltip: { trigger: "axis", ...TIP },
    legend: { textStyle: { color: "#bae6fd" }, top: 0 },
    grid: { left: 50, right: 56, top: 40, bottom: 36 },
    xAxis: { type: "category", data: cats, ...AX },
    yAxis: [{ type: "value", name: "vehicles in view", ...AX }, { type: "value", name: "score / km/h", min: 0, max: 100, ...AX, splitLine: { show: false } }],
    series: [
      { name: "Vehicles in view", type: "bar", data: vol, barMaxWidth: 26,
        itemStyle: { borderRadius: [6, 6, 0, 0], color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "#22d3ee" }, { offset: 1, color: "#1e3a8a" }]) } },
      { name: "Traffic health", type: "line", yAxisIndex: 1, data: health, smooth: true, symbolSize: 8, connectNulls: true,
        lineStyle: { width: 3, color: "#a3e635", shadowBlur: 12, shadowColor: "#a3e635" }, itemStyle: { color: "#a3e635" } },
      { name: "Avg speed (km/h)", type: "line", yAxisIndex: 1, data: speed, smooth: true, symbolSize: 7, connectNulls: true,
        lineStyle: { width: 2, type: "dashed", color: "#f0abfc" }, itemStyle: { color: "#f0abfc" } },
    ],
  };
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>{byFlight ? "Flight by flight" : "Day by day"}</h2>
        <span className="muted">{byFlight ? "each patrol flight of the day" : "days without a flight are empty: fly daily to compare reliably"}</span></div>
      <EChart option={option} height={560} />
    </div>
  );
}

function SpeedCongestion({ r }: { r: Report }) {
  const c = r.current;
  const limit = 50;
  const gauge: EChartsOption = {
    series: [{ type: "gauge", min: 0, max: 80, splitNumber: 8, radius: "92%", progress: { show: true, width: 14, itemStyle: { color: "#22d3ee", shadowBlur: 18, shadowColor: "#22d3ee" } },
      axisLine: { lineStyle: { width: 14, color: [[DEFAULT_SCALE.speed_kmh[0] / 80, "#7f1d1d"], [DEFAULT_SCALE.speed_kmh[1] / 80, "#713f12"], [1, "#14532d"]] } },
      axisTick: { show: false }, splitLine: { length: 10, lineStyle: { color: "#38bdf8" } }, axisLabel: { color: "#7dd3fc", distance: 18 },
      pointer: { itemStyle: { color: "#e0f2fe" } }, anchor: { show: true, size: 12, itemStyle: { color: "#22d3ee" } },
      title: { color: "#bae6fd", offsetCenter: [0, "72%"] }, detail: { valueAnimation: true, formatter: "{value} km/h", color: "#e0f2fe", fontSize: 26, offsetCenter: [0, "42%"] },
      data: [{ value: Math.round((c.speed_kmh ?? 0) * 10) / 10, name: "average speed" }], animationDuration: 1600 }],
  };
  const days = r.period === "day" ? r.flights.map((f) => ({ k: hhmm(f.hour), v: f.congestion_min })) : r.days.map((d) => ({ k: dlabel(d.date), v: d.kpi.congestion_min ?? null }));
  const bars: EChartsOption = {
    tooltip: { trigger: "axis", ...TIP }, grid: { left: 44, right: 12, top: 24, bottom: 34 },
    xAxis: { type: "category", data: days.map((x) => x.k), ...AX }, yAxis: { type: "value", name: "min congested", ...AX },
    series: [{ type: "bar", data: days.map((x) => x.v), barMaxWidth: 22, animationDelay: (i: number) => i * 60,
      itemStyle: { borderRadius: [6, 6, 0, 0], color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [{ offset: 0, color: "#fb7185" }, { offset: 1, color: "#7f1d1d" }]) } }],
  };
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Speed &amp; congestion</h2></div>
      <div className="two">
        <div className="panel"><EChart option={gauge} height={330} />
          <div className="mini-kpis">
            <div><span>Over the limit ({limit} km/h)</span><b>{pct(c.overspeed_share)}</b><Delta d={r.delta.overspeed_share} goodUp={false} /></div>
            <div><span>Road occupancy</span><b>{pct(c.density, 1)}</b><Delta d={r.delta.density} goodUp={false} /></div>
          </div></div>
        <div className="panel"><EChart option={bars} height={330} />
          <div className="mini-kpis">
            <div><span>Jams</span><b>{c.jams ?? 0}</b><Delta d={r.delta.jams} goodUp={false} /></div>
            <div><span>Congested time</span><b>{fmt(c.congestion_min, 1)} min</b><Delta d={r.delta.congestion_min} goodUp={false} /></div>
            <div><span>Worst level</span><b style={{ color: LEVEL_COL[c.worst_level ?? ""] }}>{c.worst_level ?? "—"}</b></div>
          </div></div>
      </div>
    </div>
  );
}

function Mix({ r }: { r: Report }) {
  const cur = r.current.classes ?? {}, prev = r.previous.classes ?? {};
  const keys = sortClasses([...new Set([...Object.keys(cur), ...Object.keys(prev)])]);
  const tot = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0) || 1;
  const pie: EChartsOption = {
    tooltip: { trigger: "item", ...TIP, formatter: "{b}: {d} %" },
    series: [{ type: "pie", roseType: "radius", radius: ["22%", "78%"], center: ["50%", "52%"], animationType: "scale", animationDuration: 1500,
      itemStyle: { borderRadius: 8, borderColor: "#030712", borderWidth: 3, shadowBlur: 20, shadowColor: "rgba(34,211,238,.25)" },
      label: { color: "#e0f2fe", formatter: "{b}\n{d}%" },
      data: keys.filter((k) => cur[k]).map((k) => ({ name: classLabel(k), value: cur[k], itemStyle: { color: classColor(k) } })) }],
  };
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Vehicle mix</h2><span className="muted">share of vehicle tracks by type</span></div>
      <div className="two">
        <div className="panel"><EChart option={pie} height={400} /></div>
        <div className="panel">
          <table className="neo"><thead><tr><th>Type</th><th>This period</th><th>{PREV[r.period]}</th><th>Change</th></tr></thead>
            <tbody>{keys.map((k) => {
              const a = (cur[k] ?? 0) / tot(cur), b = (prev[k] ?? 0) / tot(prev);
              return <tr key={k}><td><i className="dot" style={{ background: classColor(k) }} />{classLabel(k)}</td>
                <td>{pct(a, 1)}</td><td>{r.previous.flights ? pct(b, 1) : "—"}</td>
                <td>{r.previous.flights ? <span className={a > b ? "up-n" : "down-n"}>{a >= b ? "+" : ""}{((a - b) * 100).toFixed(1)} pts</span> : "—"}</td></tr>;
            })}</tbody></table>
        </div>
      </div>
    </div>
  );
}

function Incidents({ r }: { r: Report }) {
  const nav = useNavigate();
  const ci = r.current.incidents ?? {}, pi = r.previous.incidents ?? {};
  const hc = r.current.hours || 1, hp = r.previous.hours || 1;
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Incidents &amp; hotspots</h2><span className="muted">rates per flight hour, so short and long patrols compare fairly</span></div>
      <div className="inc-row">
        {Object.keys(INC_NAME).map((k) => {
          const rc = (ci[k] ?? 0) / hc, rp = (pi[k] ?? 0) / hp;
          return <div className="kpi" key={k}><span>{INC_NAME[k]}</span><b>{fmt(rc, 1)}<small>/h</small></b>
            <Delta d={r.previous.flights && rp ? ((rc - rp) / rp) * 100 : null} goodUp={false} /><small>{ci[k] ?? 0} recorded</small></div>;
        })}
      </div>
      <div className="hotspots">
        {r.hotspots.length === 0 && <div className="muted">No congestion hotspots in this period.</div>}
        {r.hotspots.slice(0, 4).map((h, i) => (
          <div className="hot" key={i} onClick={() => nav(`/cameras/${h.flight}/run?t=${Math.max(0, h.t - 2).toFixed(1)}`)} title="Open the video here">
            {h.snapshot ? <img src={withKey(`/api/files?path=${encodeURIComponent(h.snapshot)}`)} alt="" /> : <div className="noimg">no photo</div>}
            <div><b style={{ color: LEVEL_COL[h.level] }}>{h.level}</b> · {h.vehicles} vehicles · {Math.round(h.duration_s)} s</div>
            <div className="muted">{h.road ?? h.place ?? h.flight_name}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

function Places({ r, onPick }: { r: Report; onPick: (k: string) => void }) {
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Places league</h2><span className="muted">click a place to see its own report</span></div>
      <table className="neo big"><thead><tr><th>#</th><th>Place</th><th>Flights</th><th>Health</th><th>Change</th><th>Vehicles in view</th><th>Speed</th><th>Congested</th><th>Incidents/h</th><th>Ped. alerts/h</th></tr></thead>
        <tbody>{r.table.map((l, i) => {
          const h = l.current.health ?? 0, col = h >= 70 ? HEAT_HEX[0] : h >= 50 ? HEAT_HEX[1] : HEAT_HEX[2];
          return <tr key={l.key} className="click" onClick={() => onPick(l.key)}>
            <td>{i + 1}</td><td><b>{l.name}</b>{l.city && <div className="muted">{l.city}</div>}</td><td>{l.current.flights}</td>
            <td><div className="hbar"><div style={{ width: `${h}%`, background: col, boxShadow: `0 0 12px ${col}` }} /><span>{fmt(l.current.health)}</span></div></td>
            <td><Delta d={l.delta.health} goodUp /></td><td>{fmt(l.current.in_view_avg, 1)}</td><td>{fmt(l.current.speed_kmh, 1)} km/h</td>
            <td>{pct(l.current.congestion_share)}</td><td>{fmt(l.current.incidents_per_hour, 1)}</td><td>{fmt(l.current.ped_alerts_per_hour, 0)}</td></tr>;
        })}</tbody></table>
    </div>
  );
}

function Coverage({ r }: { r: Report }) {
  const entries = Object.entries(r.calendar);
  const from = entries.length ? entries[0][0] : r.start;
  const option: EChartsOption = {
    tooltip: { ...TIP, formatter: (p: unknown) => { const v = (p as { value: [string, number, number | null] }).value; return `${v[0]}<br/>${v[1]} flight(s) · health ${v[2] ?? "—"}`; } },
    visualMap: { show: true, min: 0, max: 100, dimension: 2, orient: "horizontal", left: "center", bottom: 0, text: ["healthy", "poor"],
      textStyle: { color: "#bae6fd" }, inRange: { color: [HEAT_HEX[2], HEAT_HEX[1], HEAT_HEX[0]] } },
    calendar: { range: [from, r.end > (entries.at(-1)?.[0] ?? "") ? r.end : entries.at(-1)![0]], cellSize: ["auto", 26], top: 30, left: 50, right: 20,
      itemStyle: { color: "#0b1220", borderColor: "#030712", borderWidth: 3 }, splitLine: { lineStyle: { color: "#0e7490" } },
      dayLabel: { color: "#7dd3fc", firstDay: 1 }, monthLabel: { color: "#bae6fd" }, yearLabel: { show: false } },
    series: [{ type: "heatmap", coordinateSystem: "calendar", data: entries.map(([d, v]) => [d, v.flights, v.health ?? 0]) }],
  };
  const flown = r.days.filter((d) => d.flights).length;
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Patrol coverage</h2><span className="muted">one cell per day; colour = traffic health of that day's flights</span></div>
      <EChart option={option} height={300} />
      <div className="mini-kpis wide">
        <div><span>Days flown</span><b>{flown} / {r.days.length}</b></div>
        <div><span>Flight time</span><b>{fmt(r.current.minutes)} min</b><Delta d={r.delta.hours} goodUp /></div>
        <div><span>Average start</span><b>{hhmm(r.current.avg_start_hour)}</b></div>
        <div><span>Places covered</span><b>{r.table.length}</b></div>
      </div>
    </div>
  );
}

function Actions({ r }: { r: Report }) {
  const icon = { bad: "⛔", warn: "⚠️", good: "✅", info: "ℹ️" };
  return (
    <div className="slide-body">
      <div className="slide-head"><h2>Action points</h2><span className="muted">generated from the comparison with the {PREV[r.period]}</span></div>
      <ul className="deck-insights">
        {r.insights.map((x, i) => <li key={i} className={x.level} style={{ animationDelay: `${i * 0.12}s` }}><span>{icon[x.level]}</span>{x.text}</li>)}
      </ul>
      <p className="footnote">Traffic health (0–100): 35 % speed vs the limit, 25 % road occupancy, 25 % time congested, 15 % vehicle incidents per hour (pedestrian alerts reported separately),
        weighted by flight time. Volume = vehicles in view on average (a hovering drone has no counting line); compare the same place flown the same way.
        Times in {r.tz}.</p>
    </div>
  );
}

// ------------------------------------------------------------------ page
export default function Reports() {
  const [period, setPeriod] = useState<Period>("week");
  const [anchor, setAnchor] = useState<string | null>(null);
  const [location, setLocation] = useState("all");
  const [r, setR] = useState<Report | null>(null);
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);
  const [cur, setCur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [printing, setPrinting] = useState(false);
  const deck = useRef<HTMLDivElement>(null);
  useEffect(() => {                                      // the flat print copy exists only while printing
    const on = () => setPrinting(true), off = () => setPrinting(false);
    window.addEventListener("beforeprint", on);
    window.addEventListener("afterprint", off);
    return () => { window.removeEventListener("beforeprint", on); window.removeEventListener("afterprint", off); };
  }, []);
  const exportPdf = () => { setPrinting(true); window.setTimeout(() => window.print(), 2200); };

  useEffect(() => {
    let dead = false;
    setLoading(true); setErr("");
    const q = new URLSearchParams({ period, location, ...(anchor ? { date: anchor } : {}) });
    api<Report>(`/api/reports?${q}`).then((x) => { if (!dead) { setR(x); if (!anchor) setAnchor(x.anchor); } })
      .catch((e) => !dead && setErr(errorText(e))).finally(() => !dead && setLoading(false));
    return () => { dead = true; };
  }, [period, anchor, location]);

  const slides = useMemo(() => r ? [
    { title: "Briefing", el: <Cover r={r} /> },
    { title: "3D landscape", el: <Landscape r={r} /> },
    { title: r.period === "day" ? "Flights" : "Day by day", el: <Trend r={r} /> },
    { title: "Speed & congestion", el: <SpeedCongestion r={r} /> },
    { title: "Vehicle mix", el: <Mix r={r} /> },
    { title: "Incidents", el: <Incidents r={r} /> },
    { title: "Places", el: <Places r={r} onPick={(k) => { setLocation(k); setCur(0); }} /> },
    { title: "Coverage", el: <Coverage r={r} /> },
    { title: "Action points", el: <Actions r={r} /> },
  ] : [], [r]);
  const go = useCallback((i: number) => setCur(() => Math.max(0, Math.min(slides.length - 1, i))), [slides.length]);

  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT" || (e.target as HTMLElement)?.tagName === "SELECT") return;
      if (e.key === "ArrowRight" || e.key === "PageDown") go(cur + 1);
      else if (e.key === "ArrowLeft" || e.key === "PageUp") go(cur - 1);
      else if (e.key.toLowerCase() === "p") present();
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cur, go]);
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setCur((c) => (c + 1) % Math.max(1, slides.length)), 12000);
    return () => clearInterval(t);
  }, [playing, slides.length]);

  const present = () => {
    const el = deck.current;
    if (!el) return;
    if (document.fullscreenElement) document.exitFullscreen();
    else el.requestFullscreen?.().then(() => setPlaying(true)).catch(() => undefined);
  };
  useEffect(() => {
    const f = () => { if (!document.fullscreenElement) setPlaying(false); };
    document.addEventListener("fullscreenchange", f);
    return () => document.removeEventListener("fullscreenchange", f);
  }, []);

  const shift = (n: number) => {
    if (!r) return;
    const d = new Date(r.start + "T00:00:00");
    if (period === "day") d.setDate(d.getDate() + n);
    else if (period === "week") d.setDate(d.getDate() + 7 * n);
    else d.setMonth(d.getMonth() + n);
    setAnchor(`${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`);
  };

  return (
    <div className="reports">
      <div className="reports-bar">
        <h1 style={{ margin: 0 }}>Reports</h1>
        <div className="seg">
          {(["day", "week", "month"] as Period[]).map((p) => <button key={p} className={period === p ? "on" : ""} onClick={() => { setPeriod(p); setCur(0); }}>
            {{ day: "Daily", week: "Weekly", month: "Monthly" }[p]}</button>)}
        </div>
        <button className="small" onClick={() => shift(-1)} aria-label="Previous period">◀</button>
        <input type="date" value={anchor ?? ""} onChange={(e) => e.target.value && setAnchor(e.target.value)} />
        <button className="small" onClick={() => shift(1)} aria-label="Next period">▶</button>
        <select value={location} onChange={(e) => { setLocation(e.target.value); setCur(0); }}>
          <option value="all">All places</option>
          {(r?.locations ?? []).map((l) => <option key={l.key} value={l.key}>{l.name}</option>)}
        </select>
        <div style={{ flex: 1 }} />
        {loading && <span className="sub">Loading…</span>}
        <button className="small" onClick={() => setPlaying((p) => !p)}>{playing ? "❚❚ Pause" : "▶ Auto-play"}</button>
        <button className="primary small" onClick={present} title="Full screen presentation (P)">⛶ Present</button>
        <button className="small" onClick={exportPdf} title="Print or save as PDF (all slides)">⤓ Export PDF</button>
      </div>
      {err && <div className="error">{err}</div>}
      {r && !r.available_dates.length && <div className="empty">No processed flights yet. Process DJI videos with GPS to build reports.</div>}
      {r && (
        <div className="deck" ref={deck}>
          <div className="deck-bg" />
          <div className="deck-stage">
            {slides.map((s, i) => {
              const d = i - cur, ad = Math.abs(d);
              return (
                <section key={s.title} className={`slide ${d === 0 ? "current" : ""}`} aria-hidden={d !== 0}
                  onClick={() => d !== 0 && go(i)}
                  style={{ transform: `translateX(${d * 58}%) translateZ(${-ad * 380}px) rotateY(${-d * 34}deg)`,
                    opacity: ad > 2 ? 0 : 1 - ad * 0.32, zIndex: 100 - ad, pointerEvents: ad > 2 ? "none" : "auto" }}>
                  {ad <= 1 ? s.el : <div className="slide-body center"><h2>{s.title}</h2></div>}
                </section>
              );
            })}
          </div>
          <div className="deck-nav">
            <button onClick={() => go(cur - 1)} disabled={cur === 0} aria-label="Previous slide">‹</button>
            {slides.map((s, i) => <button key={s.title} className={`dotbtn ${i === cur ? "on" : ""}`} onClick={() => go(i)} title={s.title}><span>{s.title}</span></button>)}
            <button onClick={() => go(cur + 1)} disabled={cur === slides.length - 1} aria-label="Next slide">›</button>
          </div>
          {/* print: every slide flat, one per page */}
          {printing && <div className="print-only">{slides.map((s) => <section key={s.title} className="print-slide">{s.el}</section>)}</div>}
        </div>
      )}
    </div>
  );
}
