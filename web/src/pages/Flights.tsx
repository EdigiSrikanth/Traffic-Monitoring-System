// Flight map overview: every processed video that carries GPS (DJI telemetry) on one map, with
// its route and congestion hotspots. Views: traffic status per flight, road density hexagons, the
// traffic routes (flow) and every detected object by class. Click a flight or a hotspot to open
// that video at that moment.
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, errorText, withKey } from "../api";
import { classColor, seriesColor, sortClasses } from "../colors";
import { AddressBar, baseLayers, classLabel, DRONE_COLOR, mapTiles } from "../components/FlightMap";
import type { Address } from "../components/FlightMap";
import { bandColor, DEFAULT_SCALE, HEAT_HEX, HEAT_RGB, HeatScale, legendItems } from "../overlay/heatScale";
import { ErrorBox, EVENT_LABEL } from "../components/ui";
import { LEVEL_COLORS } from "../overlay/draw";

type LL = [number, number];
interface Hotspot { t: number; level: string; vehicles: number; duration_s: number; lat: number; lon: number; snapshot: string | null }
interface Flight {
  camera_id: string; name: string; base_time: string; duration_s: number; geo: boolean;
  bbox?: [LL, LL]; centre?: LL; route?: LL[]; counts?: Record<string, number>; vehicles?: number; hotspots?: Hotspot[];
  speed_kmh?: number | null; density?: number | null; worst_level?: string | null; heat_scale?: HeatScale | null;
  hexes?: [LL[], number | null, number | null, number][];
  flows?: [LL[], number | null, number][];                                   // ribbon, km/h, vehicles
  objects?: { classes: string[]; pts: [number, number, number][]; counts: Record<string, number> } | null;
  address?: { short: string | null; road: string | null; full: string | null; lat: number; lon: number } | null;
}
type View = "status" | "density" | "flow" | "objects";
const VIEWS: { id: View; label: string; hint: string }[] = [
  { id: "status", label: "Traffic status", hint: "one badge per flight; zoom in for its density hexagons (select a flight to see only its own)" },
  { id: "density", label: "Density", hint: "share of the time each spot of road was occupied" },
  { id: "flow", label: "Flow of vehicles", hint: "the routes the traffic takes: width = vehicles, colour = speed" },
  { id: "objects", label: "Objects", hint: "every detected vehicle and person, by type (one dot per object about every second)" },
];
/** Camera names come from users: never put them into HTML unescaped (Leaflet tooltips / icons). */
const esc = (s: unknown) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
const DENS_TEXT = ["Light traffic", "Moderate traffic", "Heavy traffic"];

/** Overall indicator of a flight: [density band 0..2 or -1, label]. */
function indicator(f: Flight): [number, string] {
  const sc = f.heat_scale ?? DEFAULT_SCALE;
  const b = f.density == null ? -1 : bandColor("density", f.density, sc);
  return [b, f.density == null ? "–" : `${Math.round(f.density * 100)} % occupied`];
}

const fmtDate = (s: string) => {
  try { return new Date(s).toLocaleString(undefined, { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" }); }
  catch { return s; }
};

export default function Flights() {
  const nav = useNavigate();
  const [flights, setFlights] = useState<Flight[] | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [day, setDay] = useState("");
  const [sel, setSel] = useState<string | null>(null);
  const [view, setView] = useState<View>(() => {
    try { return (localStorage.getItem("traffic-ai-flights-view") as View) || "status"; } catch { return "status"; }
  });
  const viewRef = useRef(view);
  viewRef.current = view;
  const div = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const layers = useRef<Record<View, L.LayerGroup> | null>(null);
  const legendEl = useRef<HTMLElement | null>(null);

  // new / updated flights (a video just processed, its OpenStreetMap step done): every 30 s and when
  // the tab comes back; the map is only redrawn when something changed
  const lastFlights = useRef("");
  useEffect(() => {
    const load = () => api<Flight[]>("/api/flights").then((x) => {
      const sig = JSON.stringify(x);
      if (sig !== lastFlights.current) { lastFlights.current = sig; setFlights(x); }
    }).catch((e) => setErr(errorText(e)));
    load();
    const t = setInterval(load, 30000);
    const onVis = () => { if (document.visibilityState === "visible") load(); };
    document.addEventListener("visibilitychange", onVis);
    return () => { clearInterval(t); document.removeEventListener("visibilitychange", onVis); };
  }, []);

  const shown = useMemo(() => (flights ?? []).filter((f) => f.geo && (!day || (f.base_time ?? "").startsWith(day))),
    [flights, day]);
  const days = useMemo(() => [...new Set((flights ?? []).filter((f) => f.geo).map((f) => (f.base_time ?? "").slice(0, 10)))].sort().reverse(),
    [flights]);
  const hotspots = useMemo(() => shown.flatMap((f) => (f.hotspots ?? []).map((h) => ({ ...h, f })))
    .sort((a, b) => ({ HIGH: 3, MEDIUM: 2, LOW: 1 }[b.level] ?? 0) - ({ HIGH: 3, MEDIUM: 2, LOW: 1 }[a.level] ?? 0)
      || b.duration_s - a.duration_s), [shown]);
  const objectCounts = useMemo(() => {
    const c: Record<string, number> = {};
    for (const f of shown) if (!sel || sel === f.camera_id)
      for (const [k, n] of Object.entries(f.objects?.counts ?? {})) c[k] = (c[k] ?? 0) + n;
    return c;
  }, [shown, sel]);

  const open = (f: Flight, t = 0) => nav(`/cameras/${f.camera_id}/run?t=${t.toFixed(1)}`);
  const sc = shown[0]?.heat_scale ?? DEFAULT_SCALE;

  const setLegend = (v: View) => {
    const el = legendEl.current;
    if (!el) return;
    const sw = (c: string, round = false) => `<span class="hexsw" style="background:${c};${round ? "border-radius:50%" : ""}"></span>`;
    if (v === "status" || v === "density") {
      const { title, items } = legendItems("density", sc);
      el.innerHTML = `<b>${v === "status" ? "Traffic status" : title}</b>` +
        items.map((it, i) => `<div>${sw(`rgb(${HEAT_RGB[i].join(",")})`)}${esc(it)}</div>`).join("");
    } else if (v === "flow") {
      const { items } = legendItems("speed", sc);
      el.innerHTML = `<b>Flow of vehicles</b><div style="opacity:.75">width = vehicles</div>` +
        items.map((it, i) => `<div>${sw(HEAT_HEX[i])}${esc(it)}</div>`).join("");
    } else {
      const keys = sortClasses(Object.keys(objectCounts));
      el.innerHTML = `<b>Objects</b><div>${sw(DRONE_COLOR, true)}Drone route</div>` +
        keys.map((k) => `<div>${sw(classColor(k), true)}${esc(classLabel(k))} <b style="display:inline">${objectCounts[k]}</b></div>`).join("");
    }
  };

  const syncStatus = () => {                                   // status: badges far out, hexagons near
    const m = map.current, g = layers.current;
    if (!m || !g || viewRef.current !== "status") return;
    if (m.getZoom() >= 16) { g.density.addTo(m); g.status.remove(); } else { g.status.addTo(m); g.density.remove(); }
  };
  const applyView = (v: View) => {
    const m = map.current, g = layers.current;
    if (!m || !g) return;
    (Object.keys(g) as View[]).forEach((k) => g[k].remove());
    if (v === "status") syncStatus(); else g[v].addTo(m);
    setLegend(v);
  };

  useEffect(() => {
    if (!div.current || !shown.length) return;
    let dead = false;
    const m = L.map(div.current, { preferCanvas: true });
    map.current = m;
    mapTiles().then((tiles) => {
      if (dead) return;
      const bases = baseLayers(tiles);
      Object.values(bases)[0].addTo(m);
      const all: L.LatLngExpression[] = [];
      shown.forEach((f) => { if (f.bbox) all.push(f.bbox[0], f.bbox[1]); });
      const focus0 = shown.find((f) => f.camera_id === sel);       // a view first: layers need one
      if (focus0?.bbox) m.fitBounds(L.latLngBounds(focus0.bbox[0], focus0.bbox[1]).pad(0.3));
      else if (all.length) m.fitBounds(L.latLngBounds(all).pad(0.2));
      const g: Record<View, L.LayerGroup> = { status: L.layerGroup(), density: L.layerGroup(), flow: L.layerGroup(), objects: L.layerGroup() };
      const dots = L.canvas({ padding: 0.3 });
      shown.forEach((f, i) => {
        const col = seriesColor(i);
        // a flight selected: only its hexagons / flow / objects (flights of the same place each carry
        // their own few metres of placement error; stacked, they smear across the road)
        const mine = !sel || sel === f.camera_id;
        if (f.route?.length) {
          L.polyline(f.route, { color: col, weight: sel === f.camera_id ? 6 : 4, opacity: 0.9 })
            .bindTooltip(`${esc(f.name)} · ${esc(fmtDate(f.base_time))}${f.address?.short ? `<br>${esc(f.address.short)}` : ""}`)
            .on("click", () => open(f)).addTo(m);
          L.circleMarker(f.route[0], { radius: 6, color: "#fff", weight: 2, fillColor: col, fillOpacity: 1 })
            .bindTooltip(esc(f.name)).on("click", () => open(f)).addTo(m);
        }
        const fsc = f.heat_scale ?? DEFAULT_SCALE;
        if (mine) for (const [ring, kmh, dens, veh] of f.hexes ?? []) {
          const b = dens == null ? -1 : bandColor("density", dens, fsc);
          const c = b < 0 ? [150, 150, 150] : HEAT_RGB[b];
          L.polygon(ring, { color: `rgb(${c.map((x) => Math.round(x * 0.6)).join(",")})`, weight: 1,
            fillColor: `rgb(${c.join(",")})`, fillOpacity: 0.6 })
            .bindTooltip(`≈ ${veh} vehicles${kmh != null ? ` · ${Math.round(kmh)} km/h` : ""}${dens != null ? ` · occupied ${Math.round(dens * 100)} % of the time` : ""}`)
            .addTo(g.density);
        }
        if (mine) for (const [poly, kmh, veh] of (f.flows ?? []).slice().sort((a, b) => a[2] - b[2])) {
          const b = kmh == null ? -1 : bandColor("speed", kmh, fsc);
          L.polygon(poly, { color: "#111110", weight: 1, opacity: 0.9, fillColor: b < 0 ? "#e8e6df" : HEAT_HEX[b], fillOpacity: 0.85 })
            .bindTooltip(`${esc(f.name)}: ${veh} vehicles on this route${kmh != null ? ` · ${Math.round(kmh)} km/h` : ""}`)
            .addTo(g.flow);
        }
        const ob = f.objects;
        if (ob && mine) for (const [la, lo, c] of ob.pts) {
          const cls = ob.classes[c] ?? "";
          L.circleMarker([la, lo], { renderer: dots, radius: cls === "person" ? 2.2 : 2.8, stroke: false,
            fillColor: classColor(cls), fillOpacity: 0.85, interactive: false }).addTo(g.objects);
        }
        const [b, label] = indicator(f);
        const bcol = b < 0 ? "#8f8e86" : `rgb(${HEAT_RGB[b].join(",")})`;
        const at = f.centre ?? f.route?.[0];
        if (at) {
          const text = b < 0 ? label : `${DENS_TEXT[b]} · ${label}`;
          L.marker(at, { icon: L.divIcon({ className: "flight-badge-icon", iconSize: [0, 0],
            html: `<div class="flight-badge" style="border-color:${bcol}"><span style="background:${bcol}"></span>${esc(f.name.replace(/_/g, " "))}<br><b>${esc(text)}</b></div>` }) })
            .on("click", () => open(f)).bindTooltip("Open this video").addTo(g.status);
        }
        for (const h of f.hotspots ?? []) {
          const c = LEVEL_COLORS[h.level] ?? "#d03b3b";
          const el = document.createElement("div");
          el.className = "map-pop";
          el.innerHTML = `<b>Congestion ${esc(h.level)}</b><div>${esc(f.name)}</div><div>${Number(h.vehicles) || 0} vehicles · ${Math.round(Number(h.duration_s) || 0)} s</div>`;
          if (h.snapshot) {
            const img = document.createElement("img");
            img.src = withKey(`/api/files?path=${encodeURIComponent(h.snapshot)}`);
            el.appendChild(img);
          }
          const btn = document.createElement("button");
          btn.className = "small";
          btn.textContent = "▶ Open the video here";
          btn.onclick = () => open(f, Math.max(0, h.t - 2));
          el.appendChild(btn);
          L.circleMarker([h.lat, h.lon], { radius: 9, color: "#fff", weight: 2, fillColor: c, fillOpacity: 1 })
            .bindPopup(el, { maxWidth: 280 }).addTo(m);
        }
      });
      layers.current = g;
      L.control.layers(bases, {}, { collapsed: true }).addTo(m);
      L.control.scale({ metric: true, imperial: false }).addTo(m);
      const legend = new L.Control({ position: "bottomleft" });
      const el = document.createElement("div");
      el.className = "map-legend";
      legend.onAdd = () => el;
      legend.addTo(m);
      legendEl.current = el;
      m.on("zoomend", syncStatus);
      applyView(viewRef.current);
    });
    return () => { dead = true; layers.current = null; legendEl.current = null; m.remove(); map.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shown, sel]);

  useEffect(() => {                                            // switch view, keep the map where it is
    try { localStorage.setItem("traffic-ai-flights-view", view); } catch { /* private mode */ }
    applyView(view);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  const noGps = (flights ?? []).filter((f) => !f.geo);
  return (
    <div>
      <div className="row" style={{ marginBottom: 12 }}>
        <h1 style={{ margin: 0 }}>Flight map</h1>
        <div className="seg" role="tablist" aria-label="Map view">
          {VIEWS.map((v) => <button key={v.id} role="tab" aria-selected={view === v.id} className={view === v.id ? "on" : ""}
            title={v.hint} onClick={() => setView(v.id)}>{v.label}</button>)}
        </div>
        <span className="sub" style={{ flex: 1 }}>{VIEWS.find((v) => v.id === view)?.hint}</span>
        <span className="sub">Day</span>
        <select value={day} onChange={(e) => setDay(e.target.value)}>
          <option value="">All</option>
          {days.map((d) => <option key={d} value={d}>{d}</option>)}
        </select>
      </div>
      <ErrorBox error={err} />
      {flights && !shown.length && (
        <div className="empty">
          No flights with GPS yet. Process a DJI video recorded with <b>Video subtitles</b> on (DJI Pilot → camera
          settings); older runs get their map with <b>Build heatmap and paths</b> under the player.
        </div>
      )}
      {shown.length > 0 && (
        <div className="flights">
          <div className="flights-main">
            <div ref={div} className="flight-map" style={{ height: "68vh" }} />
            {(() => {                                          // the selected video's place, under the map
              const f = shown.find((x) => x.camera_id === sel);
              if (f?.address) return <AddressBar a={f.address as Address} name={f.name} />;
              return <div className="address-bar sub">📍 {f ? `No address known for ${f.name}` : "Select a video on the right to see its address here"}</div>;
            })()}
          </div>
          <div className="flights-side">
            <h3>Flights ({shown.length})</h3>
            {shown.map((f, i) => (
              <div key={f.camera_id} className={`flight-card ${sel === f.camera_id ? "on" : ""}`}
                onClick={() => setSel(sel === f.camera_id ? null : f.camera_id)}>
                <div className="row">
                  <span className="dot" style={{ background: seriesColor(i), borderColor: seriesColor(i) }} />
                  <b style={{ flex: 1 }}>{f.name}</b>
                  <button className="small" onClick={(e) => { e.stopPropagation(); open(f); }}>Open</button>
                </div>
                <div className="sub">{fmtDate(f.base_time)} · {Math.round(f.duration_s)} s · {f.vehicles ?? 0} vehicles</div>
                {(() => { const [b, label] = indicator(f); const col = b < 0 ? "#8f8e86" : `rgb(${HEAT_RGB[b].join(",")})`;
                  return <div style={{ color: col, fontWeight: 600, fontSize: 12.5 }}>
                    {b < 0 ? label : `${DENS_TEXT[b]} · ${label}`}</div>; })()}
                <div className="sub">
                  {Object.entries(f.counts ?? {}).filter(([k]) => k !== "pedestrian_on_carriageway")
                    .map(([k, n]) => `${n} ${k === "congestion" ? "congestion" : (EVENT_LABEL[k] ?? k).toLowerCase()}`).join(" · ") || "no incidents"}
                </div>
                {f.address?.short && <div className="vid-addr" title={`${f.address.full ?? f.address.short} (approximate)`}>📍 {f.address.short}</div>}
              </div>
            ))}
            <h3 className="mt">Congestion hotspots ({hotspots.length})</h3>
            {hotspots.length === 0 && <div className="sub">None in these flights.</div>}
            {hotspots.map((h, i) => (
              <div key={i} className="flight-card" onClick={() => open(h.f, Math.max(0, h.t - 2))}>
                <div className="row">
                  <span className="badge" style={{ borderColor: LEVEL_COLORS[h.level], color: LEVEL_COLORS[h.level], fontWeight: 700 }}>{h.level}</span>
                  <b style={{ flex: 1 }}>{h.f.name}</b>
                </div>
                <div className="sub">{h.vehicles} vehicles · {Math.round(h.duration_s)} s · at {Math.floor(h.t / 60)}:{String(Math.round(h.t % 60)).padStart(2, "0")}</div>
              </div>
            ))}
          </div>
        </div>
      )}
      {noGps.length > 0 && (
        <div className="sub mt">Without GPS (not on the map): {noGps.map((f) => f.name).join(", ")}</div>
      )}
    </div>
  );
}
