// Plays the ORIGINAL video and draws the AI results on a canvas on top, frame-exact
// (requestVideoFrameCallback). The server sends numbers only; all drawing happens here.
//
// Live cameras: the player plays the recorded session's HLS playlist (hls.js), i.e. the very
// segments the AI read. The UI works in SESSION time (what overlay frames are keyed by); the
// server's timemap converts at the video element: inside a run, session time = run offset +
// (player time - run's play start). Outages are gaps in session time. Verified frame-exact in
// headless Chrome across a reconnect.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorText, fmtNum, TimeMap, withKey } from "../api";
import { classColor, sortClasses, STATUS } from "../colors";
import { DEFAULT_LAYERS, drawOverlay, hitTest, Layers, visibleRows } from "../overlay/draw";
import { canExport, exportVideo } from "../overlay/export";
import { OverlayIndex, OverlayStore } from "../overlay/loader";
import { ClassLabel, ErrorBox, EVENT_LABEL } from "./ui";

const SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 4];
const LAYER_KEYS: [keyof Layers, string][] = [
  ["boxes", "Boxes"], ["labels", "Labels"], ["speed", "Speed"], ["traces", "Trails"],
  ["lines", "Lines"], ["zones", "Zones"], ["panel", "Info card"],
];
const MARK: Record<string, string> = {
  overspeed: STATUS.critical, wrong_way: STATUS.serious, pedestrian_on_carriageway: STATUS.serious,
  stopped: STATUS.warning, congestion: STATUS.warning, health: "#8f8e86", daynight: "#9085e9",
  stream_gap: "#8f8e86", stream_down: STATUS.critical, data_loss: STATUS.critical,
};

const loadLayers = (): Layers => {
  try {
    return { ...DEFAULT_LAYERS, ...JSON.parse(localStorage.getItem("traffic-ai-layers") || "{}") };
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
  layersRef.current = layers;
  selRef.current = sel;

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
      selected: selRef.current });
  }, [store, toSession]);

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

  useEffect(() => { draw(lastT.current); }, [layers, sel, draw, tick]);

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
    else if (e.key === "Escape") setSel(null);
  };
  const onCanvasClick = (e: React.MouseEvent) => {
    if (!store || !cvs.current) return;
    const r = cvs.current.getBoundingClientRect();
    const k = store.idx.width / r.width;
    const rows = visibleRows(store, store.frameOf(lastT.current), layers);
    const hit = hitTest(rows, (e.clientX - r.left) * k, (e.clientY - r.top) * k);
    if (hit == null) toggle();
    setSel(hit);
  };
  const fullscreen = () => stage.current?.requestFullscreen?.();

  const download = async () => {
    if (!store) return;
    setErr(null);
    const ctl = new AbortController();
    setExp({ frac: 0, ctl });
    vid.current?.pause();
    try {
      const blob = await exportVideo({
        src: withKey(`/api/cameras/${cam}/source`), store, layers, speed,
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
        <div className="seg" role="group" aria-label="Playback speed">
          {SPEEDS.map((v) => (
            <button key={v} className={v === speed ? "on" : ""} onClick={() => setSpeed(v)}>{v}×</button>
          ))}
        </div>
        {exp ? (
          <div className="row" style={{ gap: 8 }}>
            <div className="progress" style={{ width: 140 }}><div style={{ width: `${exp.frac * 100}%` }} /></div>
            <span className="sub">{Math.round(exp.frac * 100)}%</span>
            <button className="small" onClick={() => exp.ctl.abort()}>Cancel</button>
          </div>
        ) : (
          <button className="primary" onClick={download} disabled={!store || !canExport() || !idx?.processed_until_s || !!session}
            title={session ? "Downloads of live recordings come in a later phase" : canExport() ? "Built in your browser with the overlay, at the selected speed" : "Needs a browser with WebCodecs (Chrome, Edge, Safari 16.4+)"}>
            Download {speed}×
          </button>
        )}
      </div>

      <div ref={stage} className="stage" tabIndex={0} onKeyDown={onKey}
        style={{ aspectRatio: idx ? `${idx.width} / ${idx.height}` : "16 / 9" }}>
        <video ref={setVid} preload="auto" playsInline muted src={session ? undefined : withKey(`/api/cameras/${cam}/source`)}
          onLoadedMetadata={(e) => { setDur(e.currentTarget.duration); e.currentTarget.playbackRate = speed; }}
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} />
        <canvas ref={cvs} onClick={onCanvasClick} />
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
            <div key={i} className="mark" style={{ left: `${(e[0] / D) * 100}%`, background: MARK[e[1]] ?? "#8f8e86" }}
              title={`${clock(e[0])} · ${EVENT_LABEL[e[1]] ?? e[1]}${e[2] != null ? ` #${e[2]}` : ""}${e[4].kmh ? ` · ${e[4].kmh} km/h` : ""}${e[4].state ? ` · ${e[4].state}` : ""}`}
              onClick={(ev) => { ev.stopPropagation(); seek(Math.max(0, e[0] - 1)); if (e[2] != null) setSel(e[2]); }} />
          ))}
        </div>
        <button className="icon" onClick={fullscreen} title="Full screen">⤢</button>
      </div>

      {/* layers + class filters (also apply to the download) */}
      <div className="row layer-row">
        {LAYER_KEYS.map(([k, label]) => (
          <button key={k} className={`chip ${layers[k] ? "on" : ""}`} onClick={() => setLayers((l) => ({ ...l, [k]: !l[k] }))}>{label}</button>
        ))}
        <span className="divider" />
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
          Over limit only
        </button>
      </div>
      <div className="sub" style={{ marginTop: 6 }}>
        Click a vehicle for its details · <span className="kbd">space</span> play/pause · <span className="kbd">,</span> <span className="kbd">.</span> frame step · <span className="kbd">←</span> <span className="kbd">→</span> 5 s.
        Downloads are made in your browser at the selected speed, with the layers shown.
      </div>
      <ErrorBox error={err} />
      {store && sel != null && <VehicleCard store={store} tid={sel} onClose={() => setSel(null)} onSeek={seek} />}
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
