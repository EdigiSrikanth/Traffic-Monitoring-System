// Flight map of one video (services/flightmap.py -> overlay/flight.json): the drone's route from
// the DJI telemetry, the area in view and the drone marker synced to the player, events as pins
// (photo, "Play from here", Google Maps), the hexagon heatmap lying on the street map, and
// traffic-flow arrows (main driving directions, built on the ground from every frame's pose).
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, withKey } from "../api";
import { CLASS_ORDER, classColor, STATUS } from "../colors";
import { LEVEL_COLORS } from "../overlay/draw";
import { bandColor, ColorBy, DEFAULT_SCALE, HEAT_HEX, HEAT_RGB, HeatScale, legendItems } from "../overlay/heatScale";
import { EVENT_LABEL } from "./ui";

type LL = [number, number];
export interface Pin {
  t: number; type: string; lat: number; lon: number; level?: string; vehicles?: number; duration_s?: number;
  polygon?: LL[]; track_id?: number; kmh?: number | null; line?: string | null; cls?: string | null;
  snapshot?: string | null; clip?: string | null; road?: string | null;
}
export interface Address {
  road: string | null; area: string | null; city: string | null; postcode: string | null; state: string | null;
  short: string | null; full: string | null; lat: number; lon: number;
}
export interface Alignment {
  applied: boolean; theta_deg: number; scale: number; shift_en: [number, number];
  on_road_before: number; on_road_after: number;
}
export interface FlightData {
  geo: boolean; name: string; base_time: string; start_s: number; end_s: number;
  route: [number, number | null, number | null, number, number][]; views: LL[][]; pins: Pin[];
  hexes: { epoch: number; ring: LL[]; vehicles: number; kmh: number | null; density: number | null;
    flow?: [number, number, number][] }[];
  flows?: { poly: LL[]; line?: LL[]; deg: number; vehicles: number; share: number; kmh: number | null }[];
  hex_source?: "ground" | "image_epochs";
  live?: { t: number[]; classes: string[]; v: [number, number, number, number, number, number | null, number?][] };
  address?: Address | null; alignment?: Alignment; osm_status?: "pending" | "done" | "failed" | "off";
  heat_scale?: HeatScale; summary?: { bbox?: [LL, LL] };
}
export interface MapTiles { url: string; attribution: string; max_zoom: number; satellite_url: string | null; satellite_attribution: string | null }

let tilesCache: Promise<MapTiles> | null = null;
export const mapTiles = () =>
  (tilesCache ??= api<{ map_tiles: MapTiles }>("/api/meta").then((m) => m.map_tiles).catch(() => ({
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png", max_zoom: 19, satellite_url: null, satellite_attribution: null,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' })));

/** Base layers (street map, optional satellite) for a Leaflet map. */
export function baseLayers(t: MapTiles): Record<string, L.TileLayer> {
  const out: Record<string, L.TileLayer> = {
    "Street map": L.tileLayer(t.url, { attribution: t.attribution, maxZoom: t.max_zoom }) };
  if (t.satellite_url) out.Satellite = L.tileLayer(t.satellite_url, { attribution: t.satellite_attribution ?? "", maxZoom: t.max_zoom });
  return out;
}

/** Map legend (bottom left): the three colours of the current mode, with the real thresholds. */
export function legendControl(): { ctl: L.Control; set: (mode: ColorBy, sc: HeatScale) => void } {
  const ctl = new L.Control({ position: "bottomleft" });
  const el = document.createElement("div");
  el.className = "map-legend";
  ctl.onAdd = () => el;
  const set = (mode: ColorBy, sc: HeatScale) => {
    const { title, items } = legendItems(mode, sc);
    el.innerHTML = `<b>${title}</b>` + items.map((it, i) =>
      `<div><span class="hexsw" style="background:rgb(${HEAT_RGB[i].join(",")})"></span>${it.replace(/[&<>"']/g, "")}</div>`).join("");
  };
  return { ctl, set };
}

export const PIN_COLOR: Record<string, string> = {
  stopped: STATUS.warning, wrong_way: STATUS.serious, overspeed: STATUS.critical,
  pedestrian_on_carriageway: "#9085e9",
};
const COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
const compass = (deg: number) => COMPASS[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
const clock = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(0).padStart(2, "0")}`;

export function pinTitle(p: Pin): string {
  if (p.type === "congestion") return `Congestion ${p.level ?? ""}`;
  return EVENT_LABEL[p.type] ?? p.type;
}

/** Popup content (a DOM node, so the buttons can call back into React). */
export function pinPopup(p: Pin, onSeek?: (t: number) => void, extra?: HTMLElement): HTMLElement {
  const el = document.createElement("div");
  el.className = "map-pop";
  const b = document.createElement("b");
  b.textContent = pinTitle(p);
  el.appendChild(b);
  const info = document.createElement("div");
  const bits = [`at ${clock(p.t)}`];
  if (p.type === "congestion") bits.push(`${p.vehicles ?? "?"} vehicles`, `${Math.round(p.duration_s ?? 0)} s`);
  if (p.track_id != null) bits.push(`vehicle #${p.track_id}`);
  if (p.kmh != null) bits.push(`${Math.round(p.kmh)} km/h`);
  if (p.line) bits.push(`line ${p.line}`);
  info.textContent = bits.join(" · ");
  el.appendChild(info);
  if (p.road) {
    const rd = document.createElement("div");
    rd.className = "sub";
    rd.textContent = `on ${p.road}`;
    el.appendChild(rd);
  }
  if (p.snapshot) {
    const img = document.createElement("img");
    img.src = withKey(`/api/files?path=${encodeURIComponent(p.snapshot)}`);
    img.title = "Open the photo";
    img.onclick = () => window.open(img.src, "_blank");
    el.appendChild(img);
  }
  const row = document.createElement("div");
  row.className = "map-pop-row";
  if (onSeek) {
    const btn = document.createElement("button");
    btn.className = "small";
    btn.textContent = "▶ Play from here";
    btn.onclick = () => onSeek(Math.max(0, p.t - 2));
    row.appendChild(btn);
  }
  const a = document.createElement("a");
  a.className = "btn small";
  a.href = `https://www.google.com/maps?q=${p.lat},${p.lon}`;
  a.target = "_blank";
  a.rel = "noreferrer";
  a.textContent = "Google Maps";
  row.appendChild(a);
  if (extra) row.appendChild(extra);
  el.appendChild(row);
  const ll = document.createElement("div");
  ll.className = "sub";
  ll.textContent = `${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}`;
  el.appendChild(ll);
  return el;
}

/** One colour per object class on the map (Objects layer, legends, reports). */
export const CLASS_COLOR: Record<string, string> = Object.fromEntries(CLASS_ORDER.map((c) => [c, classColor(c)]));
export const DRONE_COLOR = "#00e5ff";
export const classLabel = (c: string) => ({ lcv: "LCV", auto_rickshaw: "Auto-rickshaw" } as Record<string, string>)[c]
  ?? c.charAt(0).toUpperCase() + c.slice(1).replace("_", " ");
const objIcons = new Map<string, L.DivIcon>();
/** A small arrow (moving: its heading) or dot, coloured by class; people a ring. Cached. */
function objIcon(cls: string, heading: number | null) {
  const h = heading == null ? -1 : Math.round(heading / 10) * 10;
  const key = `${cls}|${h}`;
  let ic = objIcons.get(key);
  if (!ic) {
    const col = CLASS_COLOR[cls] ?? "#e8e6df";
    const shape = cls === "person" ? `<circle r="3.6" fill="${col}" stroke="#fff" stroke-width="1.4"/>`
      : h < 0 ? `<circle r="4.5" fill="${col}" stroke="#111" stroke-width="1.2"/>`
      : `<path d="M0 -7 L5 5 L0 2.5 L-5 5 Z" fill="${col}" stroke="#111" stroke-width="1.2" transform="rotate(${h})"/>`;
    ic = L.divIcon({ className: "veh-icon", iconSize: [16, 16], iconAnchor: [8, 8],
      html: `<svg width="16" height="16" viewBox="-8 -8 16 16">${shape}</svg>` });
    objIcons.set(key, ic);
  }
  return ic;
}

/** Copy text, falling back to a hidden textarea where the clipboard API is unavailable (http). */
async function copyText(text: string): Promise<boolean> {
  try { await navigator.clipboard.writeText(text); return true; } catch { /* fall through */ }
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  const ok = document.execCommand("copy");
  ta.remove();
  return ok;
}

export function mapsLink(lat: number, lon: number) { return `https://www.google.com/maps?q=${lat.toFixed(6)},${lon.toFixed(6)}`; }

/** The place under the map: approximate address, coordinates, copy / share / open in Google Maps. */
export function AddressBar({ a, name }: { a: Address; name?: string }) {
  const [msg, setMsg] = useState("");
  const text = `${name ? name + " — " : ""}${a.full ?? a.short ?? ""} (${a.lat.toFixed(6)}, ${a.lon.toFixed(6)}) ${mapsLink(a.lat, a.lon)}`;
  const flash = (m: string) => { setMsg(m); window.setTimeout(() => setMsg(""), 2000); };
  const share = async () => {
    const nav = navigator as Navigator & { share?: (d: ShareData) => Promise<void> };
    if (nav.share) { try { await nav.share({ title: name ?? "Location", text, url: mapsLink(a.lat, a.lon) }); return; } catch { /* cancelled */ } }
    flash((await copyText(text)) ? "Copied — paste it anywhere" : "Copy failed");
  };
  return (
    <div className="address-bar">
      <div style={{ flex: 1, minWidth: 0 }}>
        <div className="address-main">📍 {a.road ?? a.short ?? "Unknown road"}</div>
        <div className="sub">{[a.road ? a.short?.replace(`${a.road}, `, "") : null, a.postcode, a.state].filter(Boolean).join(" · ")}
          {" · "}{a.lat.toFixed(6)}, {a.lon.toFixed(6)} <span title="Reverse geocoded from OpenStreetMap; the road is the one the traffic was on">(approximate)</span></div>
      </div>
      <button className="small" onClick={async () => flash((await copyText(text)) ? "Address copied" : "Copy failed")}>Copy address</button>
      <button className="small" onClick={share}>Share</button>
      <a className="btn small" href={mapsLink(a.lat, a.lon)} target="_blank" rel="noreferrer">Google Maps</a>
      {msg && <span className="sub">{msg}</span>}
    </div>
  );
}

function droneIcon(heading: number) {
  return L.divIcon({
    className: "drone-icon", iconSize: [34, 34], iconAnchor: [17, 17],
    html: `<svg width="34" height="34" viewBox="-17 -17 34 34" style="transform:rotate(${Number(heading) || 0}deg)">
      <circle r="15" fill="${DRONE_COLOR}" fill-opacity=".18" stroke="${DRONE_COLOR}" stroke-width="1.5"/>
      <circle r="10" fill="#0b1220" stroke="${DRONE_COLOR}" stroke-width="2"/>
      <path d="M0 -8 L5 5 L0 2.5 L-5 5 Z" fill="${DRONE_COLOR}"/></svg>` });
}

export type MapMode = "density" | "flow" | "objects";
const MODES: { id: MapMode; label: string; hint: string }[] = [
  { id: "density", label: "Density", hint: "How much of the time each spot of road was occupied, over the whole video" },
  { id: "flow", label: "Flow", hint: "The routes the traffic takes: width = vehicles, colour = speed" },
  { id: "objects", label: "Objects", hint: "Every detected object and the drone, moving with the video" },
];

/** The flight data of a video (null cam: skip). Shared by the player and the map.
 * `refresh`: refetch when it changes (e.g. a run finished); `poll`: also check every 10 s (while the
 * video is processing). It always checks while the map's OpenStreetMap step is still pending.
 * Refetches are quiet: no "loading" state, and the data only changes when the map did. */
export function useFlightData(cam: string | null, session?: string | null, refresh = "", poll = false) {
  const [data, setData] = useState<FlightData | null>(null);
  const [state, setState] = useState<"loading" | "none" | "ok">("loading");
  const last = useRef("");
  const fetchIt = useCallback((quiet: boolean) => {
    if (!cam) return () => undefined;
    let dead = false;
    if (!quiet) setState("loading");
    const q = session ? `?session=${encodeURIComponent(session)}` : "";
    api<FlightData>(`/api/cameras/${cam}/overlay/flight${q}`)
      .then((d) => {
        if (dead) return;
        const sig = JSON.stringify(d);
        if (sig !== last.current) { last.current = sig; setData(d); }
        setState(d.geo ? "ok" : "none");
      })
      .catch(() => { if (!dead && !quiet) setState("none"); });
    return () => { dead = true; };
  }, [cam, session]);
  useEffect(() => { last.current = ""; return fetchIt(false); }, [fetchIt]);
  useEffect(() => { if (refresh) return fetchIt(true); }, [refresh, fetchIt]);
  const pending = poll || data?.osm_status === "pending";
  useEffect(() => {
    if (!cam || !pending) return;
    const t = setInterval(() => fetchIt(true), 10000);
    return () => clearInterval(t);
  }, [cam, pending, fetchIt]);
  return { data, state };
}

const legendBox = (html: string) => {
  const ctl = new L.Control({ position: "bottomleft" });
  const el = document.createElement("div");
  el.className = "map-legend";
  el.innerHTML = html;
  ctl.onAdd = () => el;
  return { ctl, el };
};
const sw = (col: string, round = false) =>
  `<span class="hexsw" style="background:${col};${round ? "border-radius:50%" : ""}"></span>`;

export default function FlightMap({ cam, t, onSeek, height = 460, session, flight }: {
  cam: string; t: number; onSeek: (t: number) => void; height?: number; session?: string | null;
  /** the flight data when the parent already loaded it (otherwise fetched here) */
  flight?: { data: FlightData | null; state: "loading" | "none" | "ok" };
}) {
  const div = useRef<HTMLDivElement>(null);
  const own = useFlightData(flight ? null : cam, session);
  const { data, state } = flight ?? own;
  const live = useRef<{ drone: L.Marker; view: L.Polygon; objects: L.LayerGroup } | null>(null);
  const groups = useRef<Record<MapMode, L.LayerGroup> | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const legendEl = useRef<HTMLElement | null>(null);
  const seekRef = useRef(onSeek);
  seekRef.current = onSeek;
  const [mode, setMode] = useState<MapMode>(() => {
    try { return (localStorage.getItem("traffic-ai-map-mode") as MapMode) || "density"; } catch { return "density"; }
  });
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [ready, setReady] = useState(0);                  // bumps when the map layers exist
  const sc = data?.heat_scale ?? DEFAULT_SCALE;
  const hexStyle = (h: FlightData["hexes"][number]) => {
    const b = h.density == null ? -1 : bandColor("density", h.density, sc);
    const c = b < 0 ? [150, 150, 150] : HEAT_RGB[b];
    return { color: `rgb(${c.map((x) => Math.round(x * 0.6)).join(",")})`, weight: 1, fillColor: `rgb(${c.join(",")})`,
      fillOpacity: b < 0 ? 0.15 : 0.6 };
  };
  const flowStyle = (f: NonNullable<FlightData["flows"]>[number]) => {
    const b = f.kmh == null ? -1 : bandColor("speed", f.kmh, sc);
    const c = b < 0 ? "#e8e6df" : HEAT_HEX[b];
    return { color: "#0b1220", weight: 1, opacity: 0.9, fillColor: c, fillOpacity: 0.85 };
  };

  // the map and all layers, once per data set
  useEffect(() => {
    if (!data?.geo || !div.current) return;
    let dead = false;
    const m = L.map(div.current, { zoomControl: true, attributionControl: true });
    mapRef.current = m;
    const route0 = data.route.filter((r) => r[1] != null).map((r) => [r[1], r[2]] as LL);
    const bb0 = data.summary?.bbox;
    if (bb0) m.fitBounds(L.latLngBounds(bb0[0], bb0[1]).pad(0.15));
    else if (route0.length) m.fitBounds(L.latLngBounds(route0).pad(0.2));
    const legend = legendBox("");
    legendEl.current = legend.el;
    mapTiles().then((tiles) => {
      if (dead) return;
      const bases = baseLayers(tiles);
      Object.values(bases)[0].addTo(m);
      const route = route0;
      const routeLayer = L.layerGroup([
        L.polyline(route, { color: DRONE_COLOR, weight: 3, opacity: 0.8, dashArray: "2 6" }),
        L.circleMarker(route[0], { radius: 6, color: "#fff", weight: 2, fillColor: STATUS.good, fillOpacity: 1 }).bindTooltip("Take-off / start"),
        L.circleMarker(route[route.length - 1], { radius: 6, color: "#fff", weight: 2, fillColor: STATUS.critical, fillOpacity: 1 }).bindTooltip("End"),
      ]).addTo(m);
      const density = L.layerGroup(data.hexes.map((h) => L.polygon(h.ring, hexStyle(h))
        .bindTooltip(`≈ ${h.vehicles} vehicles${h.kmh != null ? ` · ${Math.round(h.kmh)} km/h` : ""}${h.density != null ? ` · occupied ${Math.round(h.density * 100)} % of the time` : ""}${
          h.flow?.length ? ` · heading ${h.flow.map(([d, n]) => `${compass(d)} (${n})`).join(", ")}` : ""}`)));
      const flow = L.layerGroup([
        ...data.hexes.map((h) => L.polygon(h.ring, { stroke: false, fillColor: "#8fa3bf", fillOpacity: 0.12, interactive: false })),
        ...(data.flows ?? []).slice().sort((a, b) => a.vehicles - b.vehicles).map((f) => L.polygon(f.poly, flowStyle(f))
          .bindTooltip(`Route: ${f.vehicles} vehicles (${Math.round(f.share * 100)} % of the traffic) heading ${compass(f.deg)}${f.kmh != null ? ` · ${Math.round(f.kmh)} km/h` : ""}`)),
      ]);
      const objects = L.layerGroup();
      groups.current = { density, flow, objects };
      const pin = (p: Pin) => {
        const col = p.type === "congestion" ? (LEVEL_COLORS[p.level ?? "LOW"] ?? STATUS.critical) : (PIN_COLOR[p.type] ?? "#8f8e86");
        const ms: L.Layer[] = [];
        if (p.polygon && p.polygon.length > 2)
          ms.push(L.polygon(p.polygon, { color: col, weight: 2, fillColor: col, fillOpacity: 0.2 }));
        const mk = L.circleMarker([p.lat, p.lon], { radius: p.type === "congestion" ? 9 : p.type === "pedestrian_on_carriageway" ? 4 : 7,
          color: "#fff", weight: 2, fillColor: col, fillOpacity: 1 });
        mk.bindPopup(() => pinPopup(p, (s) => seekRef.current(s)), { maxWidth: 280 });
        ms.push(mk);
        return ms;
      };
      const congestion = L.layerGroup(data.pins.filter((p) => p.type === "congestion").flatMap(pin)).addTo(m);
      const incidents = L.layerGroup(data.pins.filter((p) => ["stopped", "wrong_way", "overspeed"].includes(p.type)).flatMap(pin)).addTo(m);
      const peds = L.layerGroup(data.pins.filter((p) => p.type === "pedestrian_on_carriageway").flatMap(pin));
      const firstView = data.views.find((v) => v.length > 2) ?? [route[0], route[0], route[0]];
      const view = L.polygon(firstView, { color: DRONE_COLOR, weight: 2, fillColor: DRONE_COLOR, fillOpacity: 0.07, dashArray: "6 4" }).addTo(m);
      const drone = L.marker(route[0], { icon: droneIcon(data.route[0]?.[4] ?? 0), zIndexOffset: 1000 }).addTo(m)
        .bindTooltip("Drone");
      live.current = { drone, view, objects };
      groups.current[modeRef.current].addTo(m);
      L.control.layers(bases, {
        "Drone route": routeLayer, "Area in view": view, "Drone": drone,
        "Congestion": congestion, "Stopped / wrong way / overspeed": incidents, "Pedestrians on road": peds,
      }, { collapsed: true }).addTo(m);
      L.control.scale({ metric: true, imperial: false }).addTo(m);
      legend.ctl.addTo(m);
      setLegend(modeRef.current, {});
      setReady((x) => x + 1);                               // draw the objects / drone of the current time now
    });
    return () => { dead = true; live.current = null; groups.current = null; legendEl.current = null; m.remove(); mapRef.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  const setLegend = (md: MapMode, cnt: Record<string, number>) => {
    const el = legendEl.current;
    if (!el) return;
    if (md === "density") {
      const { title, items } = legendItems("density", sc);
      el.innerHTML = `<b>${title}</b>` + items.map((it, i) => `<div>${sw(`rgb(${HEAT_RGB[i].join(",")})`)}${it.replace(/[&<>"']/g, "")}</div>`).join("");
    } else if (md === "flow") {
      const { items } = legendItems("speed", sc);
      el.innerHTML = `<b>Traffic routes</b><div class="sub" style="color:inherit;opacity:.75">width = vehicles</div>` +
        items.map((it, i) => `<div>${sw(HEAT_HEX[i])}${it.replace(/[&<>"']/g, "")}</div>`).join("");
    } else {
      const cls = data?.live?.classes ?? [];
      const present = cls.filter((c) => (data?.live?.v ?? []).some((r) => cls[r[2]] === c));
      el.innerHTML = `<b>Objects now</b><div>${sw(DRONE_COLOR, true)}Drone</div>` +
        present.map((c) => `<div>${sw(CLASS_COLOR[c] ?? "#e8e6df", true)}${classLabel(c)} <b style="display:inline">${cnt[c] ?? 0}</b></div>`).join("");
    }
  };

  // switch the map mode
  useEffect(() => {
    try { localStorage.setItem("traffic-ai-map-mode", mode); } catch { /* private mode */ }
    const m = mapRef.current, g = groups.current;
    if (!m || !g) return;
    (Object.keys(g) as MapMode[]).forEach((k) => (k === mode ? g[k].addTo(m) : g[k].remove()));
    setLegend(mode, counts);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  // objects of the sample nearest the video time, grouped once per sample
  const liveBySample = useMemo(() => {
    const g = new Map<number, NonNullable<FlightData["live"]>["v"]>();
    for (const r of data?.live?.v ?? []) { const a = g.get(r[0]); if (a) a.push(r); else g.set(r[0], [r]); }
    return g;
  }, [data]);
  useEffect(() => {
    const lv = live.current;
    const L_ = data?.live;
    if (!lv || !L_ || !L_.t.length) return;
    let lo = 0, hi = L_.t.length - 1;                   // nearest sample time (binary search)
    while (lo < hi) { const mid = (lo + hi) >> 1; if (L_.t[mid] < t) lo = mid + 1; else hi = mid; }
    if (lo > 0 && Math.abs(L_.t[lo - 1] - t) < Math.abs(L_.t[lo] - t)) lo -= 1;
    lv.objects.clearLayers();
    const cnt: Record<string, number> = {};
    // the nearest sample that has objects (a track is confirmed a few frames after it appears)
    const pick = [lo, lo + 1, lo - 1, lo + 2, lo - 2, lo + 3].find((k) => k >= 0 && k < L_.t.length
      && Math.abs(L_.t[k] - t) <= 0.6 && (liveBySample.get(k)?.length ?? 0) > 0);
    if (pick != null) {
      for (const [, tid, c, lat, lon, hd, low] of liveBySample.get(pick) ?? []) {
        const cls = L_.classes[c] ?? "";
        cnt[cls] = (cnt[cls] ?? 0) + 1;
        // `low`: too far / flat in view to place within a few metres (or off every road): faded
        if (modeRef.current === "objects")
          lv.objects.addLayer(L.marker([lat, lon], { icon: objIcon(cls, hd), keyboard: false, opacity: low ? 0.35 : 1 })
            .bindTooltip(`#${tid} ${classLabel(cls)}${low ? " · approximate position" : ""}`));
      }
    }
    if (modeRef.current === "objects") { setCounts(cnt); setLegend("objects", cnt); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t, data, liveBySample, mode, ready]);

  // drone marker and the area in view follow the video
  useEffect(() => {
    const lv = live.current;
    if (!lv || !data?.geo || !data.route.length) return;
    const i = Math.min(data.route.length - 1, Math.max(0, Math.round(t - data.start_s)));
    const r = data.route[i];
    if ((data.views[i] ?? []).length < 3) return;
    if (r[1] != null && r[2] != null) {
      lv.drone.setLatLng([r[1], r[2]]);
      lv.drone.setIcon(droneIcon(r[4]));
    }
    lv.view.setLatLngs(data.views[i] ?? []);
  }, [t, data, ready]);

  if (state === "loading") return <div className="sub mt">Loading the flight map…</div>;
  if (state === "none")
    return (
      <div className="empty mt">
        No GPS in this video, so it cannot be placed on a map. On DJI drones, switch on <b>Video subtitles</b>
        (DJI Pilot → camera settings) so the flight data is recorded with the video. For videos processed before
        the Flight map existed, use <b>Build heatmap and paths</b> under the player.
      </div>
    );
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  return (
    <div className="mt">
      <div className="row" style={{ marginBottom: 6, flexWrap: "wrap", gap: 8 }}>
        <b>Flight map</b>
        <div className="seg" role="tablist" aria-label="Map layer">
          {MODES.map((x) => (
            <button key={x.id} role="tab" aria-selected={mode === x.id} className={mode === x.id ? "on" : ""}
              title={x.hint} onClick={() => setMode(x.id)}>{x.label}</button>
          ))}
        </div>
        <span className="sub">{MODES.find((x) => x.id === mode)?.hint}{mode === "objects" ? ` · ${total} in view now` : ""}</span>
      </div>
      <div ref={div} className="flight-map" style={{ height }} />
      {data?.alignment && (
        <div className="sub" style={{ marginTop: 4 }}>
          {data.alignment.applied
            ? `Placement corrected to the road network from the traffic: turned ${data.alignment.theta_deg.toFixed(1)}°, shifted ${Math.hypot(...data.alignment.shift_en).toFixed(1)} m · vehicles on a road ${Math.round(data.alignment.on_road_before * 100)} % → ${Math.round(data.alignment.on_road_after * 100)} %.`
            : `Placement from the drone's telemetry (${Math.round(data.alignment.on_road_before * 100)} % of vehicles on a mapped road; no correction needed).`}
        </div>
      )}
    </div>
  );
}
