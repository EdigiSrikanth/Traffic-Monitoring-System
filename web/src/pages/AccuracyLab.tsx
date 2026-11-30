// Accuracy lab: upload a raw DJI video; the server reads its telemetry (subtitle track + binary
// "DJI meta" stream), detects and tracks every vehicle and places each one on the map twice -
// with the OLD logic (this morning's Flight map) and the NEW logic - so the improvement can be
// seen frame by frame. Self-contained: own API (/api/geolab), own styles (lab.css, "lab-" classes).
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useEffect, useMemo, useRef, useState } from "react";
import { api, errorText, keyStore, withKey } from "../api";
import { baseLayers, mapTiles } from "../components/FlightMap";
import "./lab.css";

interface Job {
  id: string; name: string; state: "queued" | "running" | "done" | "failed"; stage?: string; progress?: number;
  created?: string; error?: string; size_mb?: number;
  params?: { takeoff_height_m: number | null; start_s: number | null; end_s: number | null };
  summary?: Summary;
}
interface Height { height_m: number; source: string; offset_m: number }
interface Align { theta_deg: number; shift_en: [number, number]; on_road_before: number; on_road_after: number; applied: boolean }
interface Summary {
  heights: { old: Height; new: Height }; rel_alt_m: number; osm: string; flyover_tracks: number; tracks: number;
  accuracy: { on_road_old: number | null; on_road_new: number | null; on_road_new_all: number | null; uncertain_new: number | null };
  alignment: { old: Align | null; new: Align | null }; telemetry: string; render: { map: string };
}
type Dot = [number, number, number, number, number, number];   // sample, track, class, lat, lon, uncertain
interface Result {
  t: number[]; t_old: number[]; classes: string[]; old: Dot[]; new: Dot[];
  route: { t: number; lat: number; lon: number; view: [number, number][] }[];
  video: { start_s: number; end_s: number };
}
interface Tele { report: { source?: string; comparison?: Record<string, any> } }

const OLD = "#ff8c28", NEW = "#00dcff";
const pct = (x: number | null | undefined) => (x == null ? "–" : `${Math.round(x * 100)} %`);
const fmt = (s?: string) => (s ? s.replace("T", " ").slice(0, 16) : "");

export default function AccuracyLab() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const busy = (jobs ?? []).some((j) => j.state === "queued" || j.state === "running");

  const load = () => api<Job[]>("/api/geolab/jobs").then((x) => {
    setJobs(x);
    setSel((s) => s ?? x.find((j) => j.state === "done")?.id ?? x[0]?.id ?? null);
  }).catch((e) => setErr(errorText(e)));
  useEffect(() => { load(); }, []);
  useEffect(() => {                                         // progress: often while something runs
    const t = setInterval(load, busy ? 3000 : 20000);
    return () => clearInterval(t);
  }, [busy]);

  const job = (jobs ?? []).find((j) => j.id === sel) ?? null;
  return (
    <div className="lab">
      <div className="lab-head">
        <h1>Accuracy lab</h1>
        <span className="sub">Upload an original DJI video: every vehicle is put on the map with the <b style={{ color: OLD }}>old</b> and
          the <b style={{ color: NEW }}>new</b> placement logic, frame by frame. Separate from the rest of the app.</span>
      </div>
      {err && <div className="error">{err}</div>}
      <div className="lab-grid">
        <div className="lab-side">
          <Upload onDone={(id) => { setSel(id); load(); }} />
          <h3>Videos ({jobs?.length ?? 0})</h3>
          {jobs?.length === 0 && <div className="sub">Nothing uploaded yet.</div>}
          {(jobs ?? []).map((j) => (
            <div key={j.id} className={`lab-card ${sel === j.id ? "on" : ""}`} onClick={() => setSel(j.id)}>
              <div className="lab-row"><b className="lab-name">{j.name}</b><span className={`lab-state ${j.state}`}>{j.state}</span></div>
              <div className="sub">{fmt(j.created)}{j.size_mb ? ` · ${j.size_mb} MB` : ""}</div>
              {(j.state === "running" || j.state === "queued") && (
                <>
                  <div className="sub">{j.stage}</div>
                  <div className="lab-bar"><span style={{ width: `${Math.round((j.progress ?? 0) * 100)}%` }} /></div>
                </>
              )}
              {j.state === "done" && j.summary && (
                <div className="sub">on road: <b style={{ color: OLD }}>{pct(j.summary.accuracy.on_road_old)}</b> →{" "}
                  <b style={{ color: NEW }}>{pct(j.summary.accuracy.on_road_new_all)}</b></div>
              )}
              {j.state === "failed" && <div className="lab-err">{j.error}</div>}
            </div>
          ))}
        </div>
        <div className="lab-main">
          {!job && <div className="empty">Upload a video to start.</div>}
          {job && job.state !== "done" && (
            <div className="lab-panel">
              <h2>{job.name}</h2>
              {job.state === "failed" ? <div className="error">{job.error}</div> : (
                <>
                  <div>{job.state === "queued" ? "Waiting for the previous video to finish…" : job.stage}</div>
                  <div className="lab-bar big"><span style={{ width: `${Math.round((job.progress ?? 0) * 100)}%` }} /></div>
                  <div className="sub">Telemetry, a playable copy of the video and the vehicle detection run in parallel;
                    then the heights, the map placement and the side-by-side video.</div>
                </>
              )}
              <DeleteButton job={job} onDone={() => { setSel(null); load(); }} />
            </div>
          )}
          {job && job.state === "done" && <JobView key={job.id} job={job} onDeleted={() => { setSel(null); load(); }} />}
        </div>
      </div>
    </div>
  );
}

function Upload({ onDone }: { onDone: (id: string) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [takeoff, setTakeoff] = useState("");
  const [start, setStart] = useState("");
  const [end, setEnd] = useState("");
  const [prog, setProg] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const send = () => {
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    fd.append("takeoff_height_m", takeoff);
    fd.append("start_s", start);
    fd.append("end_s", end);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/geolab/jobs");
    xhr.setRequestHeader("x-api-key", keyStore.get());
    xhr.upload.onprogress = (e) => e.lengthComputable && setProg(e.loaded / e.total);
    xhr.onload = () => {
      setProg(null);
      if (xhr.status === 200) { setFile(null); setName(""); onDone(JSON.parse(xhr.responseText).id); }
      else { try { setError(String(JSON.parse(xhr.responseText).detail)); } catch { setError(`upload failed (${xhr.status})`); } }
    };
    xhr.onerror = () => { setProg(null); setError("upload failed (network)"); };
    setError(null);
    setProg(0);
    xhr.send(fd);
  };
  return (
    <div className="lab-upload">
      <label className="lab-file">
        <input type="file" accept="video/*,.mp4,.mov" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <span>{file ? file.name : "Choose the original DJI video (.MP4)"}</span>
      </label>
      <input className="lab-input" placeholder="Name (optional)" value={name} onChange={(e) => setName(e.target.value)} />
      <label className="lab-field">Take-off point above the road (m)
        <input className="lab-input" type="number" step="1" placeholder="blank = automatic" value={takeoff}
          onChange={(e) => setTakeoff(e.target.value)} />
      </label>
      <div className="lab-row">
        <label className="lab-field">From (s)<input className="lab-input" type="number" min="0" placeholder="start" value={start} onChange={(e) => setStart(e.target.value)} /></label>
        <label className="lab-field">To (s)<input className="lab-input" type="number" min="0" placeholder="end" value={end} onChange={(e) => setEnd(e.target.value)} /></label>
      </div>
      <button disabled={!file || prog != null} onClick={send}>{prog != null ? `Uploading ${Math.round(prog * 100)} %` : "Upload and process"}</button>
      {error && <div className="lab-err">{error}</div>}
    </div>
  );
}

function DeleteButton({ job, onDone }: { job: Job; onDone: () => void }) {
  return (
    <button className="small lab-del" onClick={() => {
      if (!confirm(`Delete "${job.name}" and its results from the Accuracy lab?`)) return;
      api(`/api/geolab/jobs/${job.id}`, { method: "DELETE" }).then(onDone).catch((e) => alert(errorText(e)));
    }}>Delete</button>
  );
}

function JobView({ job, onDeleted }: { job: Job; onDeleted: () => void }) {
  const [res, setRes] = useState<Result | null>(null);
  const [tele, setTele] = useState<Tele | null>(null);
  const [tab, setTab] = useState<"live" | "render">("live");
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    api<Result>(`/api/geolab/jobs/${job.id}/result`).then(setRes).catch((e) => setErr(errorText(e)));
    api<Tele>(`/api/geolab/jobs/${job.id}/telemetry`).then(setTele).catch(() => setTele(null));
  }, [job.id]);
  const s = job.summary!;
  const al = (a: Align | null) => (a ? `${a.applied ? "applied" : "not applied"}: turn ${a.theta_deg}°, shift ${a.shift_en.map((x) => Math.round(x)).join(" / ")} m (on road ${pct(a.on_road_before)} → ${pct(a.on_road_after)})` : "no road fit (no OSM roads)");
  const c = tele?.report?.comparison;
  return (
    <div className="lab-panel">
      <div className="lab-row"><h2 style={{ flex: 1 }}>{job.name}</h2><DeleteButton job={job} onDone={onDeleted} /></div>
      <div className="lab-tiles">
        <Tile label="Height above the road" old={`${s.heights.old.height_m} m`} nu={`${s.heights.new.height_m} m`}
          note={`drone altitude (from take-off) ${s.rel_alt_m} m`} />
        <Tile label="Vehicles on the road" old={pct(s.accuracy.on_road_old)} nu={pct(s.accuracy.on_road_new_all)}
          note={s.osm === "roads" ? "share of positions on an OSM road surface" : "OSM roads unavailable: not measured"} />
        <Tile label="Uncertain placements" old="not flagged" nu={pct(s.accuracy.uncertain_new)} note="too far / too flat in view, or off every road" />
        <Tile label="On flyover decks" old="–" nu={String(s.flyover_tracks)} note={`of ${s.tracks} tracked vehicles`} />
      </div>
      <table className="lab-table">
        <tbody>
          <tr><td>Height, old</td><td>{s.heights.old.source}</td></tr>
          <tr><td>Height, new</td><td>{s.heights.new.source}</td></tr>
          <tr><td>Road fit, old</td><td>{al(s.alignment.old)}</td></tr>
          <tr><td>Road fit, new</td><td>{al(s.alignment.new)}</td></tr>
          <tr><td>Telemetry</td><td>{s.telemetry}</td></tr>
          {c && <tr><td>Subtitles vs binary</td><td>
            position differs by {c.position_m.median} m (max {c.position_m.max}) · altitude by {c.rel_alt_m.max} m ·
            gimbal by {c.gimbal_pitch_deg.max}° / {c.gimbal_yaw_deg.max}° · GPS precision: {c.distinct_positions.srt} distinct
            positions in the subtitles vs {c.distinct_positions.meta} in the binary stream · frames {c.frames_srt} / {c.frames_meta}
          </td></tr>}
        </tbody>
      </table>
      <div className="lab-tabs">
        <button className={tab === "live" ? "on" : ""} onClick={() => setTab("live")}>Live map</button>
        <button className={tab === "render" ? "on" : ""} onClick={() => setTab("render")}>Side-by-side video</button>
        {tab === "render" && <a className="lab-dl" href={withKey(`/api/geolab/jobs/${job.id}/video/render`)} download>Download MP4</a>}
      </div>
      {err && <div className="error">{err}</div>}
      {tab === "live" && res && <LiveView job={job} res={res} />}
      {tab === "render" && (
        <video className="lab-video wide" src={withKey(`/api/geolab/jobs/${job.id}/video/render`)} controls playsInline />
      )}
    </div>
  );
}

function Tile({ label, old, nu, note }: { label: string; old: string; nu: string; note: string }) {
  return (
    <div className="lab-tile">
      <div className="sub">{label}</div>
      <div className="lab-vals"><span style={{ color: OLD }}>{old}</span><span className="lab-arrow">→</span><span style={{ color: NEW }}>{nu}</span></div>
      <div className="sub">{note}</div>
    </div>
  );
}

function LiveView({ job, res }: { job: Job; res: Result }) {
  const video = useRef<HTMLVideoElement>(null);
  const div = useRef<HTMLDivElement>(null);
  const map = useRef<L.Map | null>(null);
  const layer = useRef<L.LayerGroup | null>(null);
  const canvas = useRef<L.Canvas | null>(null);
  const drone = useRef<{ m: L.CircleMarker; v: L.Polygon } | null>(null);
  const [t, setT] = useState(res.video.start_s);
  const [show, setShow] = useState({ old: true, nu: true, lines: true });
  const [count, setCount] = useState(0);
  const byOld = useMemo(() => group(res.old), [res]);
  const byNew = useMemo(() => group(res.new), [res]);

  useEffect(() => {                                           // the map, once
    if (!div.current) return;
    const m = L.map(div.current, { preferCanvas: true });
    map.current = m;
    const pts = res.new.length ? res.new : res.old;
    const lat = pts.map((d) => d[3]).sort((a, b) => a - b), lon = pts.map((d) => d[4]).sort((a, b) => a - b);
    const q = (a: number[], p: number) => a[Math.min(a.length - 1, Math.max(0, Math.round(p * (a.length - 1))))];
    if (pts.length) m.fitBounds(L.latLngBounds([q(lat, 0.01), q(lon, 0.01)], [q(lat, 0.99), q(lon, 0.99)]).pad(0.15));
    else if (res.route.length) m.setView([res.route[0].lat, res.route[0].lon], 17);
    mapTiles().then((tiles) => { const b = baseLayers(tiles); Object.values(b)[0].addTo(m); L.control.layers(b, {}).addTo(m); });
    L.control.scale({ metric: true, imperial: false }).addTo(m);
    const r0 = res.route[0];
    if (r0) drone.current = {
      v: L.polygon(r0.view.length ? r0.view : [[r0.lat, r0.lon]], { color: "#fff", weight: 1, fillOpacity: 0.08, interactive: false }).addTo(m),
      m: L.circleMarker([r0.lat, r0.lon], { radius: 6, color: "#000", weight: 2, fillColor: "#fff", fillOpacity: 1 }).bindTooltip("Drone").addTo(m),
    };
    layer.current = L.layerGroup().addTo(m);
    canvas.current = L.canvas({ padding: 0.2 });              // one renderer for all dots
    return () => { m.remove(); map.current = null; layer.current = null; };
  }, [res]);

  useEffect(() => {                                           // dots of the current video time
    const g = layer.current;
    if (!g) return;
    g.clearLayers();
    const ko = nearest(res.t_old, t), kn = nearest(res.t, t);
    const od = byOld.get(ko) ?? new Map(), nd = byNew.get(kn) ?? new Map();
    const r = canvas.current ?? undefined;
    if (show.lines && show.old && show.nu)
      for (const [tid, d] of nd) { const o = od.get(tid); if (o) L.polyline([[o[3], o[4]], [d[3], d[4]]], { renderer: r, color: "#555", weight: 1, interactive: false }).addTo(g); }
    if (show.old) for (const d of od.values())
      L.circleMarker([d[3], d[4]], { renderer: r, radius: 4, stroke: false, fillColor: OLD, fillOpacity: 0.95 }).bindTooltip(`#${d[1]} ${res.classes[d[2]] ?? ""} · old`).addTo(g);
    if (show.nu) for (const d of nd.values())
      L.circleMarker([d[3], d[4]], { renderer: r, radius: 4, color: d[5] ? NEW : "#000", weight: d[5] ? 2 : 1, fillColor: NEW, fillOpacity: d[5] ? 0 : 0.95 })
        .bindTooltip(`#${d[1]} ${res.classes[d[2]] ?? ""} · new${d[5] ? " (uncertain)" : ""}`).addTo(g);
    setCount(nd.size);
    const dr = drone.current;
    if (dr && res.route.length) {
      const k = nearest(res.route.map((x) => x.t), t), p = res.route[k];
      dr.m.setLatLng([p.lat, p.lon]);
      if (p.view.length > 2) dr.v.setLatLngs(p.view);
    }
  }, [t, show, byOld, byNew, res]);

  return (
    <div className="lab-live">
      <div className="lab-col">
        <video ref={video} className="lab-video" src={withKey(`/api/geolab/jobs/${job.id}/video/proxy`)} controls playsInline
          onTimeUpdate={(e) => setT(res.video.start_s + e.currentTarget.currentTime)}
          onSeeked={(e) => setT(res.video.start_s + e.currentTarget.currentTime)} />
        <div className="lab-legend">
          <label><input type="checkbox" checked={show.old} onChange={(e) => setShow({ ...show, old: e.target.checked })} /><i style={{ background: OLD }} /> old logic</label>
          <label><input type="checkbox" checked={show.nu} onChange={(e) => setShow({ ...show, nu: e.target.checked })} /><i style={{ background: NEW }} /> new logic</label>
          <label><input type="checkbox" checked={show.lines} onChange={(e) => setShow({ ...show, lines: e.target.checked })} /> old → new lines</label>
          <span className="sub">○ = new logic, uncertain · {count} vehicles now · t = {t.toFixed(1)} s</span>
        </div>
      </div>
      <div ref={div} className="lab-map" />
    </div>
  );
}

function group(dots: Dot[]) {
  const g = new Map<number, Map<number, Dot>>();
  for (const d of dots) { let m = g.get(d[0]); if (!m) g.set(d[0], (m = new Map())); m.set(d[1], d); }
  return g;
}

function nearest(ts: number[], t: number) {
  if (!ts.length) return -1;
  let lo = 0, hi = ts.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (ts[mid] < t) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(ts[lo - 1] - t) < Math.abs(ts[lo] - t) ? lo - 1 : lo;
}
