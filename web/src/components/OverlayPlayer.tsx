// Plays the ORIGINAL video and draws the AI results on a canvas on top, frame-exact
// (requestVideoFrameCallback). The server sends numbers only; all drawing happens here.
//
// Live cameras: the player plays the recorded session's HLS playlist (hls.js), i.e. the very
// segments the AI read. The UI works in SESSION time (what overlay frames are keyed by); the
// server's timemap converts at the video element: inside a run, session time = run offset +
// (player time - run's play start). Outages are gaps in session time. Verified frame-exact in
// headless Chrome across a reconnect.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorText, fmtNum, refreshMediaToken, TimeMap, withKey } from "../api";
import { classColor, sortClasses, STATUS } from "../colors";
import { applyView, DEFAULT_LAYERS, drawOverlay, hitTest, Layers, LAYERS_VERSION, LEVEL_COLORS, VIEW_ORDER, ViewName,
  visibleRows } from "../overlay/draw";
import { HEAT_HEX } from "../overlay/heatScale";
import { useSearchParams } from "react-router-dom";
import FlightMap, { useFlightData } from "./FlightMap";
import { canExport, exportVideo } from "../overlay/export";
import { OverlayIndex, OverlayStore } from "../overlay/loader";
import { arrowChar, BAND_NAMES, BAND_RGB, BadgeMode, DEFAULT_SECTIONS_OPTS } from "../overlay/sections";
import { ClassLabel, ErrorBox, EVENT_LABEL } from "./ui";

const SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 4];
type LayerItem = [keyof Layers, string, string?];
const ON_VIDEO: LayerItem[] = [
  ["boxes", "Boxes"], ["labels", "Labels", "Vehicle type and number above each box"], ["speed", "Speeds"],
  ["traces", "Trails", "Each vehicle's last seconds of path"], ["lines", "Count lines"], ["zones", "Zones"],
  ["jams", "Congestion", "Jammed areas as they happen"], ["panel", "Info card", "Counts and speeds in the corner"],
];
const ROAD_LAYERS: LayerItem[] = [
  ["paths", "Flow arrows", "The main traffic movements, found automatically, each with its vehicle count"],
  ["lanes", "My lanes", "The lanes you drew or detected in Setup, each in its own colour with its count"],
  ["laneFill", "Colour lanes by busyness", "Fill each lane green / yellow / red by how much of it is covered by vehicles right now (instead of its own colour)"],
  ["heat", "Density heatmap", "Where the road was occupied most over the whole video"],
  ["sections", "Live road density", "Colour per stretch from how packed and how slow it is right now"],
];
const VIEW_INFO: Record<ViewName, { icon: string; label: string; short: string }> = {
  traffic: { icon: "🚗", label: "Traffic", short: "vehicles, speeds, counts" },
  flow: { icon: "➜", label: "Flow", short: "where traffic goes" },
  density: { icon: "◉", label: "Density", short: "where it gets busy" },
};
const MARK: Record<string, string> = {
  overspeed: STATUS.critical, wrong_way: STATUS.serious, pedestrian_on_carriageway: STATUS.serious,
  stopped: STATUS.warning, congestion: STATUS.warning, health: "#8f8e86", daynight: "#9085e9",
  stream_gap: "#8f8e86", stream_down: STATUS.critical, data_loss: STATUS.critical,
};

const loadLayers = (): Layers => {
  try {
    const saved = JSON.parse(localStorage.getItem("traffic-ai-layers") || "{}");
    // settings saved before the Heatmap existed: new layers on, the live density fill off
    // settings saved by older versions: no coloured fills over the video (heatmap / hexagons /
    // live density off; the hexagons are on the Flight map), Demo / Clean view reset
    // settings saved by an older version: start from the Traffic view, keep the class filter and options
    const base = saved.v === LAYERS_VERSION ? saved : { hidden: saved.hidden ?? [], trailS: saved.trailS ?? 3,
      heatOpacity: saved.heatOpacity ?? 0.85, sectionsOpts: saved.sectionsOpts };
    return { ...DEFAULT_LAYERS, ...base, v: LAYERS_VERSION,
      sectionsOpts: { ...DEFAULT_SECTIONS_OPTS, ...(base.sectionsOpts ?? {}) } };
  } catch {
    return DEFAULT_LAYERS;
  }
};

const clock = (s: number) => {
  const m = Math.floor(s / 60), r = s - m * 60;
  return `${m}:${r.toFixed(1).padStart(4, "0")}`;
};

export default function OverlayPlayer({ cam, name, running, version, session }: {
  cam: string; name: string; running: boolean; version: string; session?: string | null;
}) {
  const vid = useRef<HTMLVideoElement>(null);
  const cvs = useRef<HTMLCanvasElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [store, setStore] = useState<OverlayStore | null>(null);
  const [missing, setMissing] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [layers, setLayers] = useState<Layers>(loadLayers);
  const [speed, setSpeed] = useState(1);
  const [t, setT] = useState(0);
  const [dur, setDur] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [sel, setSel] = useState<number | null>(null);
  const [selSec, setSelSec] = useState<string | null>(null);   // road density area picked by a click
  const [hover, setHover] = useState<{ x: number; y: number; si: number; slice: number } | null>(null);
  const [laneTip, setLaneTip] = useState<{ x: number; y: number; id: string } | null>(null);
  const [cellTip, setCellTip] = useState<{ x: number; y: number; veh: number; dens: number } | null>(null);
  const [building, setBuilding] = useState(false);
  // refetched when a run finishes; checked every 10 s while it runs (the map appears at the end)
  const flight = useFlightData(session ? null : cam, null, `${version}|${running}`, running);
  const [showMap, setShowMap] = useState(() => { try { return localStorage.getItem("traffic-ai-map") !== "0"; } catch { return true; } });
  const [params] = useSearchParams();
  const startT = useRef<number | null>(params.get("t") != null ? Number(params.get("t")) : null);
  const [tick, setTick] = useState(0);                         // re-render when chunks/timeline arrive
  const [exp, setExp] = useState<{ frac: number; ctl: AbortController } | null>(null);
  // the <video> element itself: it is re-created when the player switches views (e.g. from
  // "waiting for the first results" to the player), and hls.js must attach to the new one
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const setVid = useCallback((el: HTMLVideoElement | null) => { vid.current = el; setVideoEl(el); }, []);
  const [tm, setTm] = useState<TimeMap | null>(null);         // live: player time <-> session time
  const [follow, setFollow] = useState(true);                 // live: stay at the newest results
  const [held, setHeld] = useState(false);                    // live: paused, waiting for the AI
  const lastT = useRef(0);
  const tmRef = useRef<TimeMap | null>(null);
  tmRef.current = tm;
  const layersRef = useRef(layers);
  const selRef = useRef(sel);
  const selSecRef = useRef(selSec);
  layersRef.current = layers;
  selRef.current = sel;
  selSecRef.current = selSec;

  // ---- open the overlay; while the job runs, follow it as chunks are written
  useEffect(() => {
    let dead = false;
    setStore(null);
    setMissing(false);
    OverlayStore.open(cam, session).then((s) => {
      if (dead) return;
      s.onLoad = () => setTick((x) => x + 1);
      setStore(s);
    }).catch((e) => {
      if (dead) return;
      if (e instanceof ApiError && e.status === 404) setMissing(true);
      else setErr(errorText(e));
    });
    return () => { dead = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cam, version, session]);

  useEffect(() => {
    if (!running && (!store || store.idx.done)) return;
    const q = session ? `?session=${encodeURIComponent(session)}` : "";
    const iv = window.setInterval(async () => {
      try {
        if (!store) {
          const idx = await api<OverlayIndex>(`/api/cameras/${cam}/overlay/index${q}`).catch(() => null);
          if (idx) {
            const s = await OverlayStore.open(cam, session);
            s.onLoad = () => setTick((x) => x + 1);
            setMissing(false);
            setStore(s);
          }
          return;
        }
        await store.refresh();
        setTick((x) => x + 1);
      } catch { /* next poll */ }
    }, session ? 1000 : 3000);                                 // live: 2 s chunks, poll faster
    return () => clearInterval(iv);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, store, cam, session]);

  // ---- live: the session's timemap (grows as the ingest records)
  useEffect(() => {
    setTm(null);
    if (!session) return;
    let dead = false;
    const get = () => api<TimeMap>(`/api/cameras/${cam}/live/${session}/timemap`)
      .then((m) => { if (!dead) setTm(m); }).catch(() => {});
    get();
    const iv = window.setInterval(() => { if (!tmRef.current?.ended) get(); }, 2000);
    return () => { dead = true; clearInterval(iv); };
  }, [cam, session]);

  // ---- live: play the session playlist with hls.js (Safari: native HLS)
  useEffect(() => {
    const v = videoEl;
    if (!v || !session) return;
    const url = withKey(`/api/cameras/${cam}/live/${session}/index.m3u8`);
    let hls: any = null, dead = false;
    import("hls.js").then(({ default: Hls }) => {
      if (dead) return;
      if (Hls.isSupported()) {
        hls = new Hls({ startPosition: 0, maxBufferLength: 20, backBufferLength: 60 });
        hls.on(Hls.Events.ERROR, (_: unknown, d: any) => {
          if (d.fatal) setErr(`Video stream error: ${d.details}`);
        });
        hls.loadSource(url);
        hls.attachMedia(v);
      } else if (v.canPlayType("application/vnd.apple.mpegurl")) {
        v.src = url;
      } else setErr("This browser cannot play the live video (no Media Source Extensions).");
    });
    return () => { dead = true; hls?.destroy(); };
  }, [cam, session, videoEl]);

  useEffect(() => { localStorage.setItem("traffic-ai-layers", JSON.stringify(layers)); }, [layers]);
  useEffect(() => { if (vid.current) vid.current.playbackRate = speed; }, [speed]);

  // ---- player time <-> session time (identity for files)
  const toSession = useCallback((p: number) => {
    const m = tmRef.current;
    if (!session || !m || !m.runs.length) return p;
    let r = m.runs[0];
    for (const x of m.runs) if (p + 1e-6 >= x.play_start) r = x;
    return r.offset_s + (p - r.play_start);
  }, [session]);
  const toPlay = useCallback((st: number) => {
    const m = tmRef.current;
    if (!session || !m || !m.runs.length) return st;
    let r = m.runs[0];
    for (const x of m.runs) if (st + 1e-6 >= x.offset_s) r = x;
    const into = Math.min(Math.max(0, st - r.offset_s), r.duration_s);   // in an outage: next run
    return r.play_start + (st >= r.offset_s + r.duration_s && r !== m.runs[m.runs.length - 1]
      ? r.duration_s : into);
  }, [session]);

  // ---- drawing
  const draw = useCallback((playTime: number) => {
    const c = cvs.current, s = store;
    if (!c || !s) return;
    const mediaTime = toSession(playTime);                 // overlay frames are keyed by session time
    lastT.current = mediaTime;
    const rect = c.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const W = Math.max(1, Math.round(rect.width * dpr)), H = Math.max(1, Math.round(rect.height * dpr));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const ctx = c.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const scale = rect.width / s.idx.width;               // CSS px per video px
    if (!scale) return;
    ctx.setTransform(dpr * scale, 0, 0, dpr * scale, 0, 0);
    const frame = s.frameOf(mediaTime);
    s.ensure(frame);
    if (mediaTime > s.idx.processed_until_s + 1e-3 || mediaTime < s.idx.start_s - 1e-3) return;
    // labels keep a fixed on-screen size; the card shrinks with the player (same look as the export)
    const card = Math.min(1, Math.max(0.85, rect.width / 1100));
    drawOverlay({ ctx, store: s, frame, t: mediaTime, u: 1 / scale, pu: card / scale, layers: layersRef.current,
      selected: selRef.current, selectedSection: selSecRef.current, title: name });
  }, [store, toSession, name]);

  useEffect(() => {
    const v = vid.current;
    if (!v || !store) return;
    let h = 0, alive = true, shown = -1;
    const report = (p: number) => {               // the time readout: ~8 updates a second is plenty
      const x = toSession(p);
      if (Math.abs(x - shown) >= 0.12 || v.paused) { shown = x; setT(x); }
      // live: never run ahead of the AI — hold at the processed edge until results arrive
      if (session && !v.paused && x > store.idx.processed_until_s + 0.05 && !store.idx.done) {
        v.pause();
        setHeld(true);
      }
    };
    const rvfc = (v as any).requestVideoFrameCallback?.bind(v);
    if (rvfc) {
      const loop = (_: number, meta: { mediaTime: number }) => {
        if (!alive) return;
        draw(meta.mediaTime);
        report(meta.mediaTime);
        h = rvfc(loop);
      };
      h = rvfc(loop);
    } else {                                               // older browsers: animation frames
      const loop = () => {
        if (!alive) return;
        draw(v.currentTime);
        report(v.currentTime);
        h = requestAnimationFrame(loop);
      };
      h = requestAnimationFrame(loop);
    }
    const ro = new ResizeObserver(() => draw(lastT.current));
    ro.observe(v);
    draw(v.currentTime);
    return () => {
      alive = false;
      rvfc ? (v as any).cancelVideoFrameCallback?.(h) : cancelAnimationFrame(h);
      ro.disconnect();
    };
  }, [store, draw, toSession, session]);

  // live: resume when the AI has caught up; when following, jump to the newest results
  useEffect(() => {
    const v = vid.current;
    if (!session || !store || !v) return;
    const edge = store.idx.processed_until_s;
    if (held && edge > lastT.current + 1.0) {
      setHeld(false);
      v.play().catch(() => {});
    } else if (follow && !held && v.paused && edge > 0 && tm && edge - lastT.current > 6) {
      v.currentTime = toPlay(Math.max(0, edge - 2));
      v.play().catch(() => {});
    }
  }, [tick, store, session, held, follow, tm, toPlay]);

  useEffect(() => { draw(lastT.current); }, [layers, sel, selSec, draw, tick]);

  // ---- controls
  const seek = (s: number) => {                     // s: session time (= video time for files)
    const v = vid.current;
    if (!v) return;
    if (session) {
      setFollow(false);
      setHeld(false);
      v.currentTime = Math.max(0, toPlay(s));
      setT(s);
      return;
    }
    v.currentTime = Math.max(0, Math.min(s, (v.duration || dur) - 0.001));
    setT(v.currentTime);
  };
  const goLive = () => {
    const v = vid.current;
    if (!v || !store) return;
    setFollow(true);
    setHeld(false);
    v.currentTime = toPlay(Math.max(0, store.idx.processed_until_s - 2));
    v.play().catch(() => {});
  };
  const step = (n: number) => {
    const v = vid.current;
    if (!v || !store) return;
    v.pause();
    const f = store.frameOf(lastT.current) + n;
    seek((f + 0.3) / store.idx.fps);
  };
  const toggle = () => {
    const v = vid.current;
    if (!v) return;
    v.paused ? v.play() : v.pause();
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === " " || e.key === "k") { e.preventDefault(); toggle(); }
    else if (e.key === ",") step(-1);
    else if (e.key === ".") step(1);
    else if (e.key === "ArrowLeft") seek(lastT.current - 5);
    else if (e.key === "ArrowRight") seek(lastT.current + 5);
    else if (e.key === "Escape") { setSel(null); setSelSec(null); }
  };
  const onCanvasClick = (e: React.MouseEvent) => {
    if (!store || !cvs.current) return;
    const r = cvs.current.getBoundingClientRect();
    const k = store.idx.width / r.width;
    const rows = visibleRows(store, store.frameOf(lastT.current), layers);
    const x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k;
    const hit = hitTest(rows, x, y);
    setSel(hit);
    if (hit != null) return;
    const sec = layers.sections ? sectionAt(x, y) : null;   // a live density area: pick / unpick it
    if (sec) setSelSec((cur) => (cur === sec.id ? null : sec.id));
    else toggle();
  };
  const sectionAt = (x: number, y: number) => {
    const m = store?.sections;
    const ep = m?.epochAt(lastT.current);
    if (!m || !ep || !(layers.sections || layers.paths)) return null;
    const h = m.hit(ep, x, y);
    return h.si >= 0 ? { ...ep.raw.sections[h.si], si: h.si, slice: h.slice } : null;
  };
  const onCanvasMove = (e: React.MouseEvent) => {
    if (store?.heat && layers.heat && layers.heatStyle !== "smooth" && cvs.current) {   // a honeycomb cell
      const r = cvs.current.getBoundingClientRect();
      const k = store.idx.width / r.width;
      const h = store.heat.hexAt(lastT.current, (e.clientX - r.left) * k, (e.clientY - r.top) * k, "cells");
      setCellTip(h && h[5] != null ? { x: e.clientX - r.left, y: e.clientY - r.top, veh: h[3], dens: h[5] } : null);
    } else if (cellTip) setCellTip(null);
    if (store?.lanes && layers.lanes && cvs.current) {
      const r = cvs.current.getBoundingClientRect();
      const k = store.idx.width / r.width;
      const l = store.lanes.hit((e.clientX - r.left) * k, (e.clientY - r.top) * k);
      setLaneTip(l ? { x: e.clientX - r.left, y: e.clientY - r.top, id: l.id } : null);
    } else if (laneTip) setLaneTip(null);
    if (!store?.sections || !(layers.sections || layers.paths) || !cvs.current) { if (hover) setHover(null); return; }
    const r = cvs.current.getBoundingClientRect();
    const k = store.idx.width / r.width;
    const sec = sectionAt((e.clientX - r.left) * k, (e.clientY - r.top) * k);
    if (!sec) { if (hover) setHover(null); return; }
    setHover({ x: e.clientX - r.left, y: e.clientY - r.top, si: sec.si, slice: sec.slice });
  };
  const buildSections = async () => {
    if (!store) return;
    setBuilding(true);
    setErr(null);
    try {
      await store.buildSections();
      for (let i = 0; i < 120; i++) {
        await new Promise((res) => setTimeout(res, 2000));
        const ok = (await store.loadSections()) && (await store.loadHeat());
        if (ok) { setTick((x) => x + 1); return; }
      }
      throw new Error("Building the heatmap and paths is taking long: check out/logs/<camera>_sections.log.");
    } catch (e) {
      setErr(errorText(e));
    } finally {
      setBuilding(false);
    }
  };
  const hasLanes = !!store?.lanes?.data.lanes.length;
  const setView = (v: ViewName) => setLayers((l) => applyView(l, v, hasLanes));
  // lanes load after the video: Flow then shows them instead of the automatic arrows
  useEffect(() => { if (hasLanes) setLayers((l) => (l.view === "flow" ? applyView(l, "flow", true) : l)); }, [hasLanes]);
  const flip = (k: keyof Layers) => setLayers((l) => ({ ...l, [k]: !l[k], view: "custom" }));
  const togglePresent = () => setLayers((l) => ({ ...l, banner: !l.banner,
    panel: l.banner ? (l.view === "traffic" || (l.view === "custom" && l.panel)) : false }));
  const fullscreen = () => stage.current?.requestFullscreen?.();

  const download = async () => {
    if (!store) return;
    setErr(null);
    const ctl = new AbortController();
    setExp({ frac: 0, ctl });
    vid.current?.pause();
    if (!canExport()) return serverDownload(ctl);
    try {
      const blob = await exportVideo({
        src: withKey(`/api/cameras/${cam}/source`), store, layers, speed, title: name,
        from: store.idx.start_s, to: store.idx.processed_until_s,
        onProgress: (frac) => setExp((x) => (x ? { ...x, frac } : x)), signal: ctl.signal,
      });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${name.replace(/[^A-Za-z0-9_-]+/g, "_") || cam}_annotated_${speed}x.mp4`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
    } catch (e) {
      if ((e as any)?.name !== "AbortError") setErr(errorText(e));
    } finally {
      setExp(null);
    }
  };

  // Browsers allow WebCodecs only on https:// or localhost: from http://<lan-ip> the server
  // draws the same overlay onto the original video (services/render.py) and we fetch the file.
  const serverDownload = async (ctl: AbortController) => {
    const base = `/api/cameras/${cam}/export`;
    ctl.signal.addEventListener("abort", () => { api(base, { method: "DELETE" }).catch(() => {}); });
    try {
      let st = await api<{ state: string; frac?: number; error?: string }>(base, { method: "POST", json: { speed, layers } });
      while (st.state === "running") {
        await new Promise((r) => setTimeout(r, 1000));
        if (ctl.signal.aborted) return;
        st = await api(base);
        setExp((x) => (x ? { ...x, frac: st.frac ?? 0 } : x));
      }
      if (ctl.signal.aborted || st.state === "cancelled") return;
      if (st.state !== "done") throw new Error(st.error || "The server could not prepare the video.");
      await refreshMediaToken().catch(() => {});
      const a = document.createElement("a");
      a.href = withKey(`${base}/file`);
      a.download = "";
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (e) {
      if (!ctl.signal.aborted) setErr(errorText(e));
    } finally {
      setExp(null);
    }
  };

  const classes = useMemo(() => sortClasses(store?.idx.classes ?? []), [store, store?.idx.classes.length]);
  const marks = useMemo(() => (store?.tl.events ?? []).filter((e) => !(e[1] === "daynight" && e[4].initial)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [store, store?.tl.events.length]);

  if (missing && session)
    return (
      <>
        <h2>Live video</h2>
        <div className="empty">{running ? "Waiting for the first results (the first 2 seconds of video)…" : "No results for this session."}</div>
        <ErrorBox error={err} />
      </>
    );
  if (missing)
    return (
      <>
        <h2>Source video</h2>
        <video className="live-img" controls preload="metadata" src={withKey(`/api/cameras/${cam}/source`)} />
        <div className="sub" style={{ marginTop: 6 }}>
          {running ? "Results appear here as soon as the first 10 seconds are processed." : "Process the video to see detections, speeds and counts drawn over it."}
        </div>
        <ErrorBox error={err} />
      </>
    );

  const idx = store?.idx;
  const lastRun = tm?.runs[tm.runs.length - 1];
  const D = session ? (lastRun ? lastRun.offset_s + lastRun.duration_s : idx?.processed_until_s ?? 0)
    : dur || (idx ? idx.processed_until_s : 0);
  const behind = session && idx && !idx.done ? Math.max(0, D - t) : 0;
  const doneFrac = idx && D ? Math.min(1, idx.processed_until_s / D) : 0;
  const startFrac = idx && D ? idx.start_s / D : 0;

  return (
    <div className="player">
      <div className="row" style={{ marginBottom: 10 }}>
        <h2 style={{ margin: 0, flex: 1 }}>
          {session ? "Live video" : "Processed video"}
          {session && idx && !idx.done && (
            <button className={`chip ${follow && !held ? "on danger" : ""}`} style={{ marginLeft: 10 }} onClick={goLive}
              title="Jump to the newest analysed video">
              ● LIVE{behind > 0.5 ? ` · ${fmtNum(behind, 1)} s behind` : ""}
            </button>
          )}
          {held && <span className="sub" style={{ marginLeft: 8, fontWeight: 400 }}>waiting for AI results…</span>}
          {!session && idx && !idx.done && <span className="sub" style={{ marginLeft: 8, fontWeight: 400 }}>processing… {fmtNum(idx.processed_until_s, 0)} s ready</span>}
        </h2>
        <label className="sub" style={{ display: "inline-flex", alignItems: "center", gap: 6 }} title="Playback speed (downloads use it too)">
          Speed
          <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Playback speed">
            {SPEEDS.map((v) => <option key={v} value={v}>{v}×</option>)}
          </select>
        </label>
        {exp ? (
          <div className="row" style={{ gap: 8 }}>
            <div className="progress" style={{ width: 140 }}><div style={{ width: `${exp.frac * 100}%` }} /></div>
            <span className="sub">{Math.round(exp.frac * 100)}%</span>
            <button className="small" onClick={() => exp.ctl.abort()}>Cancel</button>
          </div>
        ) : (
          <button className="primary" onClick={download} disabled={!store || !idx?.processed_until_s || !!session}
            title={session ? "Downloads of live recordings come in a later phase" : canExport() ? "The video with the view you see, built in your browser at the selected speed" : "The video with the view you see, prepared on the server at the selected speed"}>
            ⤓ Download
          </button>
        )}
      </div>

      <div ref={stage} className="stage" tabIndex={0} onKeyDown={onKey}
        style={{ aspectRatio: idx ? `${idx.width} / ${idx.height}` : "16 / 9" }}>
        <video ref={setVid} preload="auto" playsInline muted src={session ? undefined : withKey(`/api/cameras/${cam}/source`)}
          onLoadedMetadata={(e) => {
            setDur(e.currentTarget.duration);
            e.currentTarget.playbackRate = speed;
            if (startT.current != null && Number.isFinite(startT.current)) {      // opened from the Flight map
              e.currentTarget.currentTime = Math.max(0, startT.current);
              startT.current = null;
            }
          }}
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
        <canvas ref={cvs} onClick={onCanvasClick} onMouseMove={onCanvasMove} onMouseLeave={() => { setHover(null); setLaneTip(null); setCellTip(null); }} />
        {cellTip && !laneTip && !hover && (() => {
          const [d0, d1] = store?.heat?.scale.density ?? [0.15, 0.4];
          const b = cellTip.dens < d0 ? 0 : cellTip.dens < d1 ? 1 : 2;
          return (
            <div className="section-tip" style={{ left: cellTip.x + 14, top: cellTip.y + 14 }}>
              <b style={{ color: HEAT_HEX[b] }}>{["Light", "Moderate", "Heavy"][b]}</b>
              <div>A vehicle stood here {Math.round(cellTip.dens * 100)} % of the time</div>
              <div className="sub">{cellTip.veh} vehicles drove over this spot · whole video</div>
            </div>
          );
        })()}
        {laneTip && store?.lanes && !hover && (() => {
          const m = store.lanes!, l = m.data.lanes.find((x) => x.id === laneTip.id);
          if (!l) return null;
          const v = m.at(l.id, t);
          const b = v ? m.band(v.occ) : 0;
          return (
            <div className="section-tip" style={{ left: laneTip.x + 14, top: laneTip.y + 14 }}>
              <b style={{ color: l.color }}>{l.name}</b>
              <div>{m.countAt(l.id, t)} vehicles so far{v ? ` · ${Math.round(v.now)} in it now` : ""}</div>
              {v && <div>Density now: <b style={{ color: ["#0ca30c", "#fab219", "#d03b3b"][b] }}>{["light", "moderate", "heavy"][b]}</b> · {Math.round(v.occ * 100)} % of the lane covered</div>}
              {v?.kmh != null && <div>Average speed now {Math.round(v.kmh)} km/h</div>}
              <div className="sub">Whole video: {l.summary.vehicles} vehicles{l.summary.mean_kmh != null ? ` · avg ${Math.round(l.summary.mean_kmh)} km/h` : ""} · see Analytics</div>
            </div>
          );
        })()}
        {hover && store?.sections && <SectionTip store={store} hover={hover} layers={layers} t={t} />}
        {!store && !err && <div className="stage-msg">Loading results…</div>}
      </div>

      {/* transport: play, time, seek bar with processed range and event markers */}
      <div className="transport">
        <button className="icon" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? "❚❚" : "▶"}</button>
        <button className="icon" onClick={() => step(-1)} title="Previous frame ( , )">‹</button>
        <button className="icon" onClick={() => step(1)} title="Next frame ( . )">›</button>
        <span className="tc">{clock(t)} / {clock(D)}</span>
        <div className="seekbar" onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          seek(((e.clientX - r.left) / r.width) * D);
        }}>
          <div className="done" style={{ left: `${startFrac * 100}%`, width: `${Math.max(0, doneFrac - startFrac) * 100}%` }} />
          <div className="head" style={{ left: `${D ? (t / D) * 100 : 0}%` }} />
          {D > 0 && marks.map((e, i) => (
            <div key={i} className="mark" style={{ left: `${(e[0] / D) * 100}%`, background: (e[1] === "congestion" && LEVEL_COLORS[e[4].level]) || (MARK[e[1]] ?? "#8f8e86") }}
              title={`${clock(e[0])} · ${EVENT_LABEL[e[1]] ?? e[1]}${e[2] != null ? ` #${e[2]}` : ""}${e[4].kmh ? ` · ${e[4].kmh} km/h` : ""}${e[4].state ? ` · ${e[4].state}` : ""}`}
              onClick={(ev) => { ev.stopPropagation(); seek(Math.max(0, e[0] - 1)); if (e[2] != null) setSel(e[2]); }} />
          ))}
        </div>
        <label className="switch" title="For presentations: a status bar with location, time, traffic status, vehicles and average speed">
          <input type="checkbox" checked={layers.banner} onChange={togglePresent} />
          <span className="track"><span /></span> Present
        </label>
        <LayersMenu layers={layers} setLayers={setLayers} flip={flip} classes={classes} hasLanes={hasLanes}
          hasSections={!!store?.sections} hasHeat={!!store?.heat} />
        <button className="icon" onClick={fullscreen} title="Full screen">⤢</button>
      </div>

      {/* views: one click for a clean picture; everything else is in the Layers menu */}
      <div className="viewbar">
        <div className="views" role="tablist" aria-label="View">
          {VIEW_ORDER.map((v) => (
            <button key={v} role="tab" aria-selected={layers.view === v} className={`view-tab ${layers.view === v ? "on" : ""}`}
              onClick={() => setView(v)}>
              <span className="vi" aria-hidden>{VIEW_INFO[v].icon}</span>
              <span><b>{VIEW_INFO[v].label}</b><small>{VIEW_INFO[v].short}</small></span>
            </button>
          ))}
        </div>
      </div>
      {store && <ViewHint store={store} layers={layers} running={running} building={building} onBuild={buildSections}
        onReset={() => setView("traffic")} selSec={selSec} clearSel={() => setSelSec(null)} />}
      <ErrorBox error={err} />
      {!session && (
        <button className="disclosure" aria-expanded={showMap} title="The drone's route, the area in view and the events on a street map"
          onClick={() => setShowMap((v) => { try { localStorage.setItem("traffic-ai-map", v ? "0" : "1"); } catch { /* private mode */ } return !v; })}>
          <span className="caret">{showMap ? "▾" : "▸"}</span> Flight map
        </button>
      )}
      {showMap && !session && <FlightMap cam={cam} t={t} onSeek={seek} flight={flight} />}
      {store && <JamList store={store} onSeek={seek} />}
      {store && sel != null && <VehicleCard store={store} tid={sel} onClose={() => setSel(null)} onSeek={seek} />}
    </div>
  );
}

const pct = (x: number) => `${Math.round(x * 100)} %`;

const Scale = ({ names }: { names: [string, string, string] }) => (
  <span className="scale">
    {names.map((n, i) => <span key={n}><i style={{ background: HEAT_HEX[i] }} />{n}</span>)}
  </span>
);

/** One line under the views: what this view shows, its colour key, and what to do when data is missing. */
function ViewHint({ store, layers, running, building, onBuild, onReset, selSec, clearSel }: {
  store: OverlayStore; layers: Layers; running: boolean; building: boolean; onBuild: () => void; onReset: () => void;
  selSec: string | null; clearSel: () => void;
}) {
  const processing = running && !store.idx.done;
  const needs = (layers.paths || layers.sections) && !store.sections || layers.heat && !store.heat;
  const lanes = layers.lanes && store.lanes;
  let text: React.ReactNode;
  if (layers.view === "traffic") text = <>Every vehicle with its type and speed, your count lines and zones, and congestion as it happens. Click a vehicle for its details.</>;
  else if (layers.view === "flow") text = lanes
    ? <>Your lanes, each in its own colour, with the vehicles that used them. The dot on each label shows how busy the lane is right now: <Scale names={["light", "moderate", "heavy"]} /></>
    : <>The main traffic movements, found automatically, with the vehicles that made each one. Hover an arrow for details · add your own lanes in Setup → Lanes.</>;
  else if (layers.view === "density") text = <>How much of the time each spot of the road had a vehicle on it, over the whole video: <Scale names={["light", "moderate", "heavy"]} /> · hover a cell for its numbers</>;
  else text = <>Custom layers. <button className="link" onClick={onReset}>Back to the Traffic view</button></>;
  return (
    <div className="view-hint">
      <span>{text}</span>
      {needs && (processing
        ? <span className="sub">· appears after the first 30 s of video are processed</span>
        : <button className="small" onClick={onBuild} disabled={building}>{building ? "Preparing…" : "Prepare flow and density for this video"}</button>)}
      {selSec && <button className="small" onClick={clearSel}>Show all directions</button>}
    </div>
  );
}

/** The ⚙ Layers menu: every single layer, the vehicle types and the fine-tuning options. */
function LayersMenu({ layers, setLayers, flip, classes, hasLanes, hasSections, hasHeat }: {
  layers: Layers; setLayers: React.Dispatch<React.SetStateAction<Layers>>; flip: (k: keyof Layers) => void;
  classes: string[]; hasLanes: boolean; hasSections: boolean; hasHeat: boolean;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !ref.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", close); };
  }, [open]);
  const setOpts = (o: Partial<Layers["sectionsOpts"]>) =>
    setLayers((l) => ({ ...l, sectionsOpts: { ...DEFAULT_SECTIONS_OPTS, ...l.sectionsOpts, ...o } }));
  const n = layers.hidden.length + (layers.overOnly ? 1 : 0);
  const avail: Partial<Record<keyof Layers, boolean>> = { lanes: hasLanes, laneFill: hasLanes };
  const item = ([k, label, tip]: LayerItem) => (
    <label key={k} className={`check ${avail[k] === false ? "off" : ""}`} title={avail[k] === false ? "No lanes yet: add them in Setup → Lanes" : tip}>
      <input type="checkbox" checked={!!layers[k]} disabled={avail[k] === false} onChange={() => flip(k)} /> {label}
    </label>
  );
  return (
    <div className="menu-wrap" ref={ref}>
      <button className={open ? "on" : ""} onClick={() => setOpen((o) => !o)} aria-expanded={open} aria-haspopup="dialog">
        ⚙ Layers{n > 0 && <span className="count">{n} filter{n > 1 ? "s" : ""}</span>}
      </button>
      {open && (
        <div className="menu" role="dialog" aria-label="Layers">
          <div className="menu-cols">
            <div>
              <h4>On the video</h4>
              {ON_VIDEO.map(item)}
            </div>
            <div>
              <h4>Road analytics</h4>
              {ROAD_LAYERS.map(item)}
              {!hasSections && !hasHeat && <div className="sub">Flow and density are prepared after processing.</div>}
            </div>
          </div>
          <h4>Vehicle types</h4>
          <div className="row" style={{ gap: 6 }}>
            {classes.map((c) => {
              const off = layers.hidden.includes(c);
              return (
                <button key={c} className={`chip ${off ? "" : "on"}`} onClick={() => setLayers((l) => ({
                  ...l, hidden: off ? l.hidden.filter((x) => x !== c) : [...l.hidden, c] }))}>
                  <span className="dot" style={{ background: off ? "transparent" : classColor(c), borderColor: classColor(c) }} />
                  {c.replace("_", " ")}
                </button>
              );
            })}
            <button className={`chip ${layers.overOnly ? "on danger" : ""}`} onClick={() => setLayers((l) => ({ ...l, overOnly: !l.overOnly }))}>
              Only over the limit
            </button>
          </div>
          {(layers.traces || layers.paths || layers.heat || layers.sections) && <h4>Options</h4>}
          <div className="opts">
            {layers.traces && (
              <div className="row">
                <span className="sub">Trail length</span>
                <div className="seg" role="group" aria-label="Trail length">
                  {[1, 3, 5].map((x) => (
                    <button key={x} className={layers.trailS === x ? "on" : ""} onClick={() => setLayers((l) => ({ ...l, trailS: x }))}>{x} s</button>
                  ))}
                </div>
                <label className="check"><input type="checkbox" checked={layers.pedTrails} onChange={() => setLayers((l) => ({ ...l, pedTrails: !l.pedTrails }))} /> People trails</label>
              </div>
            )}
            {layers.paths && (
              <div className="row">
                <span className="sub">Arrow counts</span>
                <div className="seg" role="group" aria-label="Count shown on each arrow">
                  {(["total", "now", "both", "off"] as BadgeMode[]).map((b) => (
                    <button key={b} className={layers.sectionsOpts.badge === b ? "on" : ""} onClick={() => setOpts({ badge: b })}>
                      {{ total: "So far", now: "Right now", both: "Both", off: "Hide" }[b]}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {layers.heat && (
              <div className="row">
                <span className="sub">Heatmap look</span>
                <div className="seg" role="group" aria-label="Heatmap look">
                  {([["cells", "Honeycomb"], ["smooth", "Smooth"]] as const).map(([k, label]) => (
                    <button key={k} className={(layers.heatStyle === "smooth" ? "smooth" : "cells") === k ? "on" : ""}
                      onClick={() => setLayers((l) => ({ ...l, heatStyle: k }))}>{label}</button>
                  ))}
                </div>
              </div>
            )}
            {layers.heat && (
              <label className="row sub">
                Heatmap strength
                <input type="range" min={20} max={100} step={5} value={Math.round((layers.heatOpacity ?? 0.85) * 100)}
                  onChange={(e) => setLayers((l) => ({ ...l, heatOpacity: +e.target.value / 100 }))} />
              </label>
            )}
            {layers.sections && (
              <div className="row">
                <span className="sub">Live density averaged over</span>
                <div className="seg" role="group" aria-label="Density averaged over">
                  {[0, 2, 5].map((w) => (
                    <button key={w} className={layers.sectionsOpts.window === w ? "on" : ""} onClick={() => setOpts({ window: w })}>
                      {w ? `${w} s` : "Instant"}
                    </button>
                  ))}
                </div>
                <input type="range" min={10} max={70} step={5} value={Math.round(layers.sectionsOpts.opacity * 100)} aria-label="Live density strength"
                  onChange={(e) => setOpts({ opacity: +e.target.value / 100 })} />
              </div>
            )}
          </div>
          <div className="menu-foot sub">
            <span className="kbd">space</span> play/pause · <span className="kbd">,</span> <span className="kbd">.</span> frame step · <span className="kbd">←</span> <span className="kbd">→</span> 5 s · downloads show the layers you see
          </div>
        </div>
      )}
    </div>
  );
}

/** Hover card for a road density area: direction, counts and the measured occupancy. */
function SectionTip({ store, hover, layers, t }: {
  store: OverlayStore; hover: { x: number; y: number; si: number; slice: number }; layers: Layers; t: number;
}) {
  const m = store.sections!;
  const ep = m.epochAt(t);
  if (!ep || hover.si >= ep.raw.sections.length) return null;
  const s = ep.raw.sections[hover.si];
  const cls = store.idx.classes;
  const hidden = new Set(cls.flatMap((c, i) => (layers.hidden.includes(c) ? [i] : [])));
  const byClass = [...m.totalsByClass(ep, hover.si, t, hidden).entries()].sort((a, b) => b[1] - a[1]);
  const total = byClass.reduce((a, b) => a + b[1], 0);
  const last = m.last && m.last.ep === ep ? m.last : null;
  const occ = last ? last.occ[hover.slice] ?? 0 : null;
  const kmh = last ? last.kmh[hover.slice] ?? NaN : NaN;
  const lvl = occ != null ? m.level(occ, kmh) : 0;
  const w = layers.sectionsOpts.window;
  return (
    <div className="section-tip" style={{ left: hover.x + 14, top: hover.y + 14 }}>
      <b>{s.kind === "junction" ? "Junction centre" : `${arrowChar(s.arrow_deg ?? s.heading_deg)} Direction ${hover.si + 1}`}</b>
      <div>{total} vehicles so far{byClass.length > 0 && ": "}{byClass.slice(0, 4).map(([c, n]) => `${cls[c]?.replace("_", " ")} ${n}`).join(" · ")}</div>
      {last && <div>{last.now[hover.si]} on it now</div>}
      {occ != null && (
        <div>
          Here: <b style={{ color: `rgb(${BAND_RGB[lvl].join(",")})` }}>{BAND_NAMES[lvl]}</b>
          {" · "}{pct(occ)} of the road covered{Number.isFinite(kmh) ? ` · ${Math.round(kmh)} km/h` : ""}
          <span className="sub">{w ? ` (last ${w} s)` : " (this frame)"}</span>
        </div>
      )}
      <div className="sub">Click to highlight this direction.</div>
    </div>
  );
}

function VehicleCard({ store, tid, onClose, onSeek }: {
  store: OverlayStore; tid: number; onClose: () => void; onSeek: (t: number) => void;
}) {
  const v = store.tl.vehicles.find((x) => x[0] === tid);
  const cross = store.tl.crossings.filter((c) => c[4] === tid);
  const evs = store.tl.events.filter((e) => e[2] === tid);
  const series = store.speedSeries(tid);
  const lim = store.idx.limit_kmh;
  return (
    <div className="vehicle-card mt">
      <div className="row">
        <b style={{ fontSize: 15 }}>Vehicle #{tid}</b>
        {v && <ClassLabel cls={v[1]} />}
        <div style={{ flex: 1 }} />
        {v && <button className="small" onClick={() => onSeek(v[4])}>Jump to first sighting</button>}
        <button className="small" onClick={onClose}>Close</button>
      </div>
      {v ? (
        <div className="grid g4 mt" style={{ gap: 10 }}>
          <Stat label="Speed (whole track)" value={fmtNum(v[2], 0)} unit="km/h" bad={lim != null && v[2] != null && v[2] > lim} />
          <Stat label="Peak (95th pct)" value={fmtNum(v[3], 0)} unit="km/h" />
          <Stat label="Time in view" value={fmtNum(v[5] - v[4], 1)} unit="s" />
          <Stat label="Route" value={v[6] || v[7] ? `${v[6] ?? "?"} → ${v[7] ?? "?"}` : "–"} />
        </div>
      ) : (
        <div className="sub mt">Still in view, or too short to keep; final speed is stored when the track ends.</div>
      )}
      {series.length > 2 && <Spark data={series} limit={lim} />}
      {(cross.length > 0 || evs.length > 0) && (
        <div className="sub mt">
          {cross.map((c, i) => <div key={i}>{clock(c[0])} crossed {c[1]} ({c[2]}){c[5] != null ? ` at ${c[5]} km/h` : ""}</div>)}
          {evs.map((e, i) => <div key={`e${i}`}>{clock(e[0])} {EVENT_LABEL[e[1]] ?? e[1]}</div>)}
        </div>
      )}
    </div>
  );
}

const Stat = ({ label, value, unit, bad }: { label: string; value: string; unit?: string; bad?: boolean }) => (
  <div>
    <div className="sub">{label}</div>
    <div style={{ fontSize: 20, fontWeight: 600, color: bad ? STATUS.critical : undefined }}>
      {value}{unit && <span className="sub" style={{ marginLeft: 4, fontWeight: 400 }}>{unit}</span>}
    </div>
  </div>
);

/** Live speed of the selected vehicle over its time in view (from the loaded chunks). */
function Spark({ data, limit }: { data: [number, number][]; limit: number | null }) {
  const W = 600, H = 90, pad = 4;
  const t0 = data[0][0], t1 = data[data.length - 1][0] || t0 + 1;
  const vmax = Math.max(limit ?? 0, ...data.map((d) => d[1])) * 1.1 || 1;
  const x = (t: number) => pad + ((t - t0) / (t1 - t0 || 1)) * (W - 2 * pad);
  const y = (v: number) => H - pad - (v / vmax) * (H - 2 * pad);
  const path = data.map((d, i) => `${i ? "L" : "M"}${x(d[0]).toFixed(1)},${y(d[1]).toFixed(1)}`).join("");
  return (
    <div className="mt">
      <div className="sub">Live speed while in view (km/h){limit ? ` · dashed line = limit ${limit}` : ""}</div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: 90 }} preserveAspectRatio="none">
        {limit != null && <line x1={0} x2={W} y1={y(limit)} y2={y(limit)} stroke={STATUS.critical} strokeDasharray="5 4" strokeWidth={1} vectorEffect="non-scaling-stroke" />}
        <path d={path} fill="none" stroke="#3987e5" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="row sub" style={{ justifyContent: "space-between" }}>
        <span>{clock(t0)}</span><span>max {Math.max(...data.map((d) => d[1])).toFixed(0)} km/h</span><span>{clock(t1)}</span>
      </div>
    </div>
  );
}

/** The jams of this video: one row per area, its peak level, vehicles and how long it lasted. */
function JamList({ store, onSeek }: { store: OverlayStore; onSeek: (t: number) => void }) {
  const jams = useMemo(() => {
    const m = new Map<number, { id: number; start: number; level: string; vehicles: number; dur: number; done: boolean; atEnd: boolean }>();
    for (const e of store.tl.events) {
      const p = e[4] ?? {};
      if (p.jam_id == null) continue;
      if (e[1] === "congestion") {
        const j = m.get(p.jam_id) ?? { id: p.jam_id, start: e[0] - (p.duration_s ?? 0), level: p.level, vehicles: 0, dur: 0, done: false, atEnd: false };
        j.level = p.level;
        j.vehicles = Math.max(j.vehicles, p.vehicles ?? 0);
        j.dur = Math.max(j.dur, p.duration_s ?? 0);
        m.set(p.jam_id, j);
      } else if (e[1] === "congestion_cleared" && m.has(p.jam_id)) {
        const j = m.get(p.jam_id)!;
        j.dur = p.duration_s ?? j.dur;
        j.start = e[0] - j.dur;
        j.vehicles = Math.max(j.vehicles, p.peak_vehicles ?? 0);
        j.done = true;
        j.atEnd = String(p.reason ?? "").startsWith("still");
      }
    }
    return [...m.values()].sort((a, b) => a.start - b.start);
  }, [store, store.tl.events.length]);
  if (!jams.length) return null;
  const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  return (
    <div className="card" style={{ marginTop: 10 }}>
      <h3>Congestion in this video ({jams.length})</h3>
      <table>
        <thead><tr><th>From</th><th>Area</th><th>Level</th><th>Vehicles stuck</th><th>Lasted</th><th /></tr></thead>
        <tbody>
          {jams.map((j) => (
            <tr key={j.id}>
              <td className="sub">{mmss(j.start)}</td>
              <td>#{j.id}</td>
              <td><span className="badge" style={{ borderColor: LEVEL_COLORS[j.level], color: LEVEL_COLORS[j.level], fontWeight: 700 }}>{j.level}</span></td>
              <td>{j.vehicles}</td>
              <td>{Math.round(j.dur)} s{j.atEnd ? " (still jammed at the end)" : j.done ? "" : " (so far)"}</td>
              <td><button className="small" onClick={() => onSeek(Math.max(0, j.start - 1))}>Show</button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
