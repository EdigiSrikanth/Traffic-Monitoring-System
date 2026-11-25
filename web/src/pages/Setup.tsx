import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Arrow, Circle, Group, Image as KImage, Layer, Line, Stage, Text } from "react-konva";
import type Konva from "konva";
import {
  CameraCfg, CameraRow, LineCfg, Meta, Pt, VideoMeta, ZoneCfg, ZoneKind, api, errorText, fmtDur, isLive, withKey, zoneKinds,
} from "../api";
import { ZONE_COLORS } from "../colors";
import { ErrorBox, Modal, StatusBadge } from "../components/ui";

type Mode = "select" | "line" | "zone" | "calib" | "ruler" | "ref";
type Sel = { kind: "line" | "zone" | "calib"; i: number } | null;

const CAL_LABELS = ["TL", "TR", "BR", "BL"];
const LINE_COLOR = "#f0efec";
const CAL_COLOR = "#fab219";
const ZONE_KIND_OPTS: [ZoneKind, string][] = [
  ["generic", "generic (occupancy)"],
  ["arm", "arm (turning movements)"],
  ["carriageway", "carriageway (pedestrian alerts)"],
  ["crossing", "pedestrian crossing"],
  ["stop_allowed", "stop allowed (signal/parking)"],
];
// pedestrian alert = "in a carriageway and NOT in a crossing": both on one zone never alerts
const KIND_CLASH: Partial<Record<ZoneKind, ZoneKind>> = { carriageway: "crossing", crossing: "carriageway" };

function inNormal(p1: Pt, p2: Pt): Pt {
  // sv.LineZone(start=p1, end=p2): moving along (dy, -dx) counts as "in" (verified in tests)
  const dx = p2[0] - p1[0], dy = p2[1] - p1[1];
  const n = Math.hypot(dx, dy) || 1;
  return [dy / n, -dx / n];
}

function nextId(prefix: string, ids: string[]) {
  let i = 1;
  while (ids.includes(`${prefix}_${i}`)) i++;
  return `${prefix}_${i}`;
}

export default function Setup() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const [row, setRow] = useState<CameraRow | null>(null);
  const [cfg, setCfg] = useState<CameraCfg | null>(null);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [dirty, setDirty] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [tab, setTab] = useState<"geometry" | "settings">("geometry");
  const [mode, setMode] = useState<Mode>("select");
  const [sel, setSel] = useState<Sel>(null);
  const [draft, setDraft] = useState<Pt[]>([]);
  const [t, setT] = useState(0);
  const [preview, setPreview] = useState<string | null>(null);
  const [ruler, setRuler] = useState<{ pts: Pt[]; d: number | null; err?: string } | null>(null);
  const [geom, setGeom] = useState<any>(null);

  const load = useCallback(async () => {
    try {
      const [r, m] = await Promise.all([api<CameraRow>(`/api/cameras/${id}`), api<Meta>("/api/meta")]);
      setRow(r);
      setCfg(r.config!);
      setMeta(m);
      setT((r.config!.source.start_s || 0) + 1);
      setDirty(false);
    } catch (e) {
      setError(errorText(e));
    }
  }, [id]);
  useEffect(() => {
    load();
  }, [load]);

  // poll while the video is being converted
  useEffect(() => {
    if (row?.status !== "preparing") return;
    const tm = setInterval(load, 3000);
    return () => clearInterval(tm);
  }, [row?.status, load]);

  const geomKey = cfg ? JSON.stringify([cfg.source, cfg.calibration, cfg.speed]) : "";
  useEffect(() => {
    if (!cfg) return;
    setGeom({ loading: true });
    const tm = setTimeout(() => {
      api(`/api/cameras/${id}/geometry`, { method: "POST", json: cfg }).then(setGeom).catch((e) => setGeom({ error: errorText(e) }));
    }, 500);
    return () => clearTimeout(tm);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [geomKey, id]);

  const update = (fn: (c: CameraCfg) => void) => {
    setCfg((c) => {
      if (!c) return c;
      const n = structuredClone(c);
      fn(n);
      return n;
    });
    setDirty(true);
    setSaved(null);
  };

  // keyboard: Esc cancels a drawing, Enter closes a zone, Delete removes the selection
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "SELECT") return;
      if (e.key === "Escape") {
        setDraft([]);
        setMode("select");
      }
      if (e.key === "Enter" && mode === "zone") finishZone();
      if ((e.key === "Delete" || e.key === "Backspace") && sel) removeSel();
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  });

  const finishZone = () => {
    if (draft.length < 3) return;
    update((c) => {
      const zid = nextId("zone", c.zones.map((z) => z.id));
      c.zones.push({ id: zid, polygon: draft, kind: "generic", kinds: ["generic"], length_m: null, stop_line: null });
      setSel({ kind: "zone", i: c.zones.length - 1 });
    });
    setDraft([]);
    setMode("select");
  };

  const removeSel = () => {
    if (!sel) return;
    update((c) => {
      if (sel.kind === "line") {
        const lid = c.lines[sel.i].id;
        c.lines.splice(sel.i, 1);
        c.zones.forEach((z) => z.stop_line === lid && (z.stop_line = null));
      } else if (sel.kind === "zone") {
        const zid = c.zones[sel.i].id;
        c.zones.splice(sel.i, 1);
        if (c.daynight.roi === zid) c.daynight.roi = null;
      } else c.calibration = null;
    });
    setSel(null);
  };

  const onCanvasClick = (p: Pt) => {
    if (mode === "line") {
      const d = [...draft, p];
      if (d.length === 2) {
        update((c) => {
          c.lines.push({
            id: nextId("line", c.lines.map((l) => l.id)), points: [d[0], d[1]], in_direction_label: "in",
            out_direction_label: "out", forbidden_direction: null, min_crossing_threshold: 2, capacity_vph: null,
          });
          setSel({ kind: "line", i: c.lines.length - 1 });
        });
        setDraft([]);
        setMode("select");
      } else setDraft(d);
    } else if (mode === "zone") {
      setDraft([...draft, p]);
    } else if (mode === "ruler") {
      const d = ruler && ruler.pts.length === 1 ? [...ruler.pts, p] : [p];
      setRuler({ pts: d, d: null });
      if (d.length === 2)
        api(`/api/cameras/${id}/measure`, { method: "POST", json: { config: cfg, points: d, t } })
          .then((r) => setRuler({ pts: d, d: r.distance_m }))
          .catch((e) => setRuler({ pts: d, d: null, err: errorText(e) }));
    } else if (mode === "ref") {
      const d = [...draft, p];
      if (d.length === 2) {
        update((c) => {
          c.speed.height_source = "reference";
          c.speed.reference = { points: [d[0], d[1]], length_m: c.speed.reference?.length_m ?? 3.5, t };
        });
        setDraft([]);
        setMode("select");
      } else setDraft(d);
    } else if (mode === "calib") {
      const d = [...draft, p];
      if (d.length === 4) {
        update((c) => {
          c.calibration = {
            image_points: d, world_size_m: c.calibration?.world_size_m ?? [7, 20], world_points: null, gsd_m_per_px: null,
          };
        });
        setSel({ kind: "calib", i: 0 });
        setDraft([]);
        setMode("select");
      } else setDraft(d);
    }
  };

  const save = async (): Promise<boolean> => {
    if (!cfg) return false;
    setError(null);
    try {
      const c = await api<CameraCfg>(`/api/cameras/${id}`, { method: "PUT", json: cfg });
      setCfg(c);
      setDirty(false);
      setSaved("Saved");
      return true;
    } catch (e) {
      setError(errorText(e));
      return false;
    }
  };

  const saveAndRun = async () => {
    if (await save()) {
      try {
        await api(`/api/cameras/${id}/start`, { method: "POST", json: {} });
        nav(`/cameras/${id}/run`);
      } catch (e) {
        setError(errorText(e));
      }
    }
  };

  const showPreview = async () => {
    if (!cfg?.calibration) return;
    setError(null);
    try {
      const r = await fetch(`/api/cameras/${id}/calibration/preview`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-api-key": localStorage.getItem("traffic-ai-key") ?? "" },
        body: JSON.stringify({ calibration: cfg.calibration, t }),
      });
      if (!r.ok) throw new Error((await r.json()).detail ?? r.statusText);
      setPreview(URL.createObjectURL(await r.blob()));
    } catch (e) {
      setError(errorText(e));
    }
  };

  if (!cfg || !row) return <>{error ? <ErrorBox error={error} /> : <div className="empty">Loading…</div>}</>;
  const vm = row.meta as VideoMeta;
  const busy = ["running", "queued"].includes(row.status);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{cfg.name || cfg.id}</h1>
          <div className="sub">
            Setup · {vm.width}×{vm.height} · {vm.fps} fps · {fmtDur(vm.duration_s)}
          </div>
        </div>
        <StatusBadge status={row.status} />
        <div className="grow" />
        {saved && !dirty && <span className="sub">{saved}</span>}
        {dirty && <span className="sub">Unsaved changes</span>}
        <button onClick={save} disabled={!dirty || busy}>Save</button>
        <button className="primary" onClick={saveAndRun} disabled={busy || row.status === "preparing"}>{isLive(cfg) ? "Save & go live" : <>Save &amp; process</>}</button>
        <Link className="btn" to={`/cameras/${id}/run`}>Run view</Link>
        <Link className="btn" to={`/cameras/${id}/analytics`}>Analytics</Link>
      </div>
      {row.status === "preparing" && <div className="info">Converting the video to constant frame rate… the editor unlocks when it is done.</div>}
      {busy && <div className="info">A processing job is running; stop it before editing.</div>}
      <ErrorBox error={error} />

      <div className="editor mt">
        <div className="card">
          <div className="toolbar">
            {(["select", "line", "zone", "ruler"] as Mode[]).map((m) => (
              <button key={m} className={`toggle ${mode === m ? "on" : ""}`} onClick={() => { setMode(m); setDraft([]); if (m !== "ruler") setRuler(null); }}>
                {{ select: "Select / move", line: "Draw count line", zone: "Draw zone", ruler: "Measure distance", calib: "", ref: "" }[m]}
              </button>
            ))}
            {cfg.calibration?.gsd_m_per_px == null && cfg.calibration && (
              <button className={`toggle ${mode === "calib" ? "on" : ""}`} onClick={() => { setMode("calib"); setDraft([]); }}>Calibrate (4 points)</button>
            )}
            {sel && <button className="danger" onClick={removeSel}>Delete selected</button>}
            <div style={{ flex: 1 }} />
            <span className="sub">
              {mode === "line" && "Click two points across the road."}
              {mode === "zone" && <>Click corners; <span className="kbd">Enter</span> or double-click to close.</>}
              {mode === "calib" && "Click TL, TR, BR, BL of a real rectangle on the road (far edge first)."}
              {mode === "select" && "Drag handles to adjust. Green arrow = 'in' direction."}
              {mode === "ruler" && (ruler?.d != null ? <b style={{ color: "#f0efec" }}>{ruler.d.toFixed(2)} m on the road</b>
                : ruler?.err ? <span style={{ color: "#ff8b8b" }}>{ruler.err}</span> : "Click two points on the road to measure the distance between them.")}
              {mode === "ref" && "Click both ends of a distance you know on the road (e.g. a measured marking)."}
            </span>
          </div>
          <Canvas
            id={id} t={t} width={vm.width} height={vm.height} cfg={cfg} mode={mode} draft={draft} sel={sel} ruler={ruler}
            onSelect={setSel} onClick={onCanvasClick} onDblClick={() => mode === "zone" && finishZone()}
            onMove={(kind, i, j, p) => update((c) => {
              if (kind === "line") c.lines[i].points[j] = p;
              else if (kind === "zone") c.zones[i].polygon[j] = p;
              else if (c.calibration?.image_points) c.calibration.image_points[j] = p;
            })}
          />
          {isLive(cfg) ? (
            <div className="row mt">
              <span className="sub" style={{ flex: 1 }}>
                Live frame: the newest recorded frame, or one taken from the camera.
                {cfg.source.stream?.mode === "push" && " Push cameras show a frame once something is publishing."}
              </span>
              <button className="small" onClick={() => setT((x) => x + 1)}>Refresh frame</button>
            </div>
          ) : (
            <>
              <div className="row mt">
                <span className="sub" style={{ width: 90 }}>Frame at {t.toFixed(1)} s</span>
                <input type="range" min={0} max={Math.max(0, (vm.duration_s || 1) - 0.5)} step={0.5} value={t}
                  onChange={(e) => setT(+e.target.value)} style={{ flex: 1 }} />
                <button className="small" onClick={() => update((c) => { c.source.start_s = t; })}>Set as start</button>
                <button className="small" onClick={() => update((c) => { c.source.end_s = t; })}>Set as end</button>
              </div>
              <div className="sub" style={{ marginTop: 6 }}>
                Processing segment: {cfg.source.start_s.toFixed(1)} s → {cfg.source.end_s != null ? `${cfg.source.end_s.toFixed(1)} s` : "end of video"}
                {(cfg.source.start_s > 0 || cfg.source.end_s != null) && (
                  <button className="small" style={{ marginLeft: 8 }} onClick={() => update((c) => { c.source.start_s = 0; c.source.end_s = null; })}>Whole video</button>
                )}
              </div>
            </>
          )}
        </div>

        <div className="side">
          <div className="tabs">
            <button className={tab === "geometry" ? "on" : ""} onClick={() => setTab("geometry")}>Lines, zones, calibration</button>
            <button className={tab === "settings" ? "on" : ""} onClick={() => setTab("settings")}>Settings</button>
          </div>
          {tab === "geometry" ? (
            <Geometry cfg={cfg} sel={sel} setSel={setSel} update={update} meta={meta} onPreview={showPreview} video={vm}
              geom={geom} startRef={() => { setMode("ref"); setDraft([]); }} t={t} />
          ) : (
            <Settings cfg={cfg} update={update} meta={meta} />
          )}
        </div>
      </div>
      {preview && (
        <Modal title="Bird's-eye check: lane markings should be straight and parallel" onClose={() => setPreview(null)}>
          <img src={preview} style={{ maxWidth: "85vw", maxHeight: "78vh", display: "block" }} />
        </Modal>
      )}
    </>
  );
}

// ------------------------------------------------------------------ canvas
function Canvas(props: {
  id: string; t: number; width: number; height: number; cfg: CameraCfg; mode: Mode; draft: Pt[]; sel: Sel;
  ruler: { pts: Pt[]; d: number | null } | null;
  onSelect: (s: Sel) => void; onClick: (p: Pt) => void; onDblClick: () => void;
  onMove: (kind: "line" | "zone" | "calib", i: number, j: number, p: Pt) => void;
}) {
  const { cfg, mode, draft, sel } = props;
  const wrap = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(900);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const [hover, setHover] = useState<Pt | null>(null);

  useEffect(() => {
    const ro = new ResizeObserver(() => wrap.current && setW(wrap.current.clientWidth));
    if (wrap.current) ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const tm = setTimeout(() => {
      const im = new window.Image();
      im.onload = () => setImg(im);
      im.src = withKey(`/api/cameras/${props.id}/snapshot?t=${props.t}`);
    }, 250);
    return () => clearTimeout(tm);
  }, [props.id, props.t]);

  const s = w / (props.width || 1920);
  const h = (props.height || 1080) * s;
  const toSrc = (stage: Konva.Stage): Pt | null => {
    const p = stage.getPointerPosition();
    return p ? [Math.round(p.x / s), Math.round(p.y / s)] : null;
  };
  const flat = (pts: Pt[]) => pts.flatMap(([x, y]) => [x * s, y * s]);
  const handle = (kind: "line" | "zone" | "calib", i: number, j: number, p: Pt, color: string, label?: string) => (
    <Group key={`${kind}-${i}-${j}`}>
      <Circle
        x={p[0] * s} y={p[1] * s} radius={6} fill={color} stroke="#000" strokeWidth={1.5}
        draggable={mode === "select"}
        onDragMove={(e) => props.onMove(kind, i, j, [Math.round(e.target.x() / s), Math.round(e.target.y() / s)])}
        onMouseDown={() => props.onSelect({ kind, i })}
      />
      {label && <Text x={p[0] * s + 8} y={p[1] * s - 18} text={label} fill={color} fontSize={13} fontStyle="bold" />}
    </Group>
  );
  const drawing = mode !== "select";

  return (
    <div ref={wrap} className="canvas-wrap" style={{ cursor: drawing ? "crosshair" : "default" }}>
      <Stage
        width={w} height={h}
        onClick={(e) => {
          if (!drawing) {
            if (e.target === e.target.getStage() || e.target.getClassName() === "Image") props.onSelect(null);
            return;
          }
          const p = toSrc(e.target.getStage()!);
          if (!p) return;
          if (mode === "zone" && draft.length >= 3) {
            const [fx, fy] = draft[0];
            if (Math.hypot((fx - p[0]) * s, (fy - p[1]) * s) < 10) return props.onDblClick();
          }
          props.onClick(p);
        }}
        onDblClick={props.onDblClick}
        onMouseMove={(e) => drawing && setHover(toSrc(e.target.getStage()!))}
      >
        <Layer>
          {img && <KImage image={img} width={w} height={h} />}
          {/* zones */}
          {cfg.zones.map((z: ZoneCfg, i) => {
            const c = ZONE_COLORS[z.kind] ?? "#199e70";
            const isSel = sel?.kind === "zone" && sel.i === i;
            return (
              <Group key={`z${i}`}>
                <Line points={flat(z.polygon)} closed stroke={c} strokeWidth={isSel ? 3 : 2} fill={c + "26"}
                  onClick={() => !drawing && props.onSelect({ kind: "zone", i })} />
                {zoneKinds(z).length > 1 && (   /* several jobs: dashed outline in the 2nd kind's colour */
                  <Line points={flat(z.polygon)} closed stroke={ZONE_COLORS[zoneKinds(z)[1]] ?? c} strokeWidth={2}
                    dash={[8, 8]} listening={false} />
                )}
                <Text x={z.polygon[0][0] * s + 4} y={z.polygon[0][1] * s + 4}
                  text={`${z.id} (${zoneKinds(z).join(" + ")})`} fill={c} fontSize={12} />
                {isSel && z.polygon.map((p, j) => handle("zone", i, j, p, c))}
              </Group>
            );
          })}
          {/* calibration */}
          {cfg.calibration?.image_points && (
            <Group>
              <Line points={flat(cfg.calibration.image_points.slice(0, 4))} closed stroke={CAL_COLOR} strokeWidth={2} dash={[8, 6]}
                onClick={() => !drawing && props.onSelect({ kind: "calib", i: 0 })} />
              {cfg.calibration.image_points.map((p, j) =>
                sel?.kind === "calib" || mode === "select"
                  ? handle("calib", 0, j, p, CAL_COLOR, CAL_LABELS[j] ?? String(j + 1))
                  : null)}
            </Group>
          )}
          {/* lines */}
          {cfg.lines.map((l: LineCfg, i) => {
            const [p1, p2] = l.points;
            const n = inNormal(p1, p2);
            const mid: Pt = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2];
            const isSel = sel?.kind === "line" && sel.i === i;
            return (
              <Group key={`l${i}`}>
                <Line points={flat([p1, p2])} stroke={LINE_COLOR} strokeWidth={isSel ? 4 : 3} hitStrokeWidth={14}
                  onClick={() => !drawing && props.onSelect({ kind: "line", i })} />
                <Arrow points={[mid[0] * s, mid[1] * s, mid[0] * s + n[0] * 36, mid[1] * s + n[1] * 36]}
                  stroke="#0ca30c" fill="#0ca30c" strokeWidth={3} pointerLength={9} pointerWidth={9} />
                <Text x={p1[0] * s} y={p1[1] * s - 18} text={`${l.id}  in: ${l.in_direction_label}`} fill={LINE_COLOR} fontSize={12} />
                {(isSel || mode === "select") && [p1, p2].map((p, j) => handle("line", i, j, p, isSel ? "#3987e5" : LINE_COLOR))}
              </Group>
            );
          })}
          {/* reference distance */}
          {cfg.speed.height_source === "reference" && cfg.speed.reference && (
            <Group listening={false}>
              <Line points={flat(cfg.speed.reference.points)} stroke="#d55181" strokeWidth={3} />
              {cfg.speed.reference.points.map((p, j) => <Circle key={j} x={p[0] * s} y={p[1] * s} radius={5} fill="#d55181" />)}
              <Text x={cfg.speed.reference.points[1][0] * s + 8} y={cfg.speed.reference.points[1][1] * s - 8}
                text={`reference ${cfg.speed.reference.length_m} m`} fill="#d55181" fontSize={13} fontStyle="bold" />
            </Group>
          )}
          {/* ruler */}
          {props.ruler && props.ruler.pts.length > 0 && (
            <Group listening={false}>
              <Line points={flat(props.ruler.pts.length === 1 && hover ? [props.ruler.pts[0], hover] : props.ruler.pts)}
                stroke="#fab219" strokeWidth={2.5} dash={[8, 5]} />
              {props.ruler.pts.map((p, j) => <Circle key={j} x={p[0] * s} y={p[1] * s} radius={5} fill="#fab219" />)}
              {props.ruler.d != null && (
                <Text x={props.ruler.pts[1][0] * s + 10} y={props.ruler.pts[1][1] * s - 10} text={`${props.ruler.d.toFixed(2)} m`}
                  fill="#fab219" fontSize={16} fontStyle="bold" shadowColor="#000" shadowBlur={4} />
              )}
            </Group>
          )}
          {/* drawing in progress */}
          {draft.length > 0 && (
            <Group listening={false}>
              <Line points={flat(hover ? [...draft, hover] : draft)} stroke={mode === "calib" ? CAL_COLOR : "#3987e5"}
                strokeWidth={2} dash={[6, 4]} closed={false} />
              {draft.map((p, j) => (
                <Circle key={j} x={p[0] * s} y={p[1] * s} radius={5} fill={mode === "calib" ? CAL_COLOR : "#3987e5"} />
              ))}
              {mode === "calib" && draft.map((p, j) => (
                <Text key={`t${j}`} x={p[0] * s + 8} y={p[1] * s - 18} text={CAL_LABELS[j]} fill={CAL_COLOR} fontSize={13} />
              ))}
            </Group>
          )}
        </Layer>
      </Stage>
    </div>
  );
}

// ------------------------------------------------------------------ side panels
type Upd = (fn: (c: CameraCfg) => void) => void;

const num = (v: string) => (v === "" ? null : Number(v));

function Geometry({ cfg, sel, setSel, update, onPreview, video, geom, startRef }: {
  cfg: CameraCfg; sel: Sel; setSel: (s: Sel) => void; update: Upd; meta: Meta | null; onPreview: () => void;
  video: VideoMeta; geom: any; startRef: () => void; t: number;
}) {
  const cal = cfg.calibration;
  const calType = cal ? (cal.gsd_m_per_px != null ? "gsd" : "homography") : cfg.speed.auto ? "auto" : "none";
  return (
    <>
      <div className="card stack">
        <h3>Count lines ({cfg.lines.length})</h3>
        {cfg.lines.length === 0 && <div className="sub">Use “Draw count line” and click two points across the road.</div>}
        {cfg.lines.map((l, i) => (
          <div key={i} className={`item ${sel?.kind === "line" && sel.i === i ? "sel" : ""}`} onClick={() => setSel({ kind: "line", i })}>
            <div className="item-head">
              <input value={l.id} onChange={(e) => update((c) => {
                const old = c.lines[i].id;
                c.lines[i].id = e.target.value;
                c.zones.forEach((z) => z.stop_line === old && (z.stop_line = e.target.value));
              })} />
              <button className="small" title="Swap which side is 'in'" onClick={() => update((c) => {
                const [a, b] = c.lines[i].points;
                c.lines[i].points = [b, a];
              })}>Flip ⇅</button>
            </div>
            <div className="fields">
              <label className="field">“in” label<input value={l.in_direction_label} onChange={(e) => update((c) => { c.lines[i].in_direction_label = e.target.value; })} /></label>
              <label className="field">“out” label<input value={l.out_direction_label} onChange={(e) => update((c) => { c.lines[i].out_direction_label = e.target.value; })} /></label>
              <label className="field">Wrong-way direction
                <select value={l.forbidden_direction ?? ""} onChange={(e) => update((c) => { c.lines[i].forbidden_direction = (e.target.value || null) as any; })}>
                  <option value="">none</option><option value="in">in</option><option value="out">out</option>
                </select>
              </label>
              <label className="field">Capacity (PCU/h)<input type="number" value={l.capacity_vph ?? ""} placeholder="for LOS"
                onChange={(e) => update((c) => { c.lines[i].capacity_vph = num(e.target.value); })} /></label>
            </div>
          </div>
        ))}
      </div>

      <div className="card stack">
        <h3>Zones ({cfg.zones.length})</h3>
        {cfg.zones.length === 0 && <div className="sub">Optional: junction arms (turning movements), carriageway, crossings, stop areas.</div>}
        {cfg.zones.map((z, i) => (
          <div key={i} className={`item ${sel?.kind === "zone" && sel.i === i ? "sel" : ""}`} onClick={() => setSel({ kind: "zone", i })}>
            <div className="item-head">
              <span className="swatch" style={{ background: ZONE_COLORS[z.kind] }} />
              <input value={z.id} onChange={(e) => update((c) => {
                if (c.daynight.roi === c.zones[i].id) c.daynight.roi = e.target.value;
                c.zones[i].id = e.target.value;
              })} />
            </div>
            <div className="fields">
              <div className="field" style={{ gridColumn: "1 / -1" }}>Used for (tick one or more; every zone also measures occupancy)
                <div className="row" style={{ flexWrap: "wrap", gap: "4px 14px" }}>
                  {ZONE_KIND_OPTS.map(([k, label]) => {
                    const ks = zoneKinds(z);
                    const clash = KIND_CLASH[k];
                    const blocked = !!clash && ks.includes(clash);
                    return (
                      <label key={k} className="row sub" title={blocked ? "A zone can't be both carriageway and pedestrian crossing: pedestrians in it would never raise an alert. Draw the crossing as its own zone." : undefined}
                        style={blocked ? { opacity: 0.45 } : undefined}>
                        <input type="checkbox" checked={ks.includes(k)} disabled={blocked}
                          onChange={(e) => update((c) => {
                            // generic = occupancy only: ticking it clears the others, ticking another clears it
                            let next = k === "generic" ? [] as ZoneKind[]
                              : zoneKinds(c.zones[i]).filter((x) => x !== "generic" && x !== k) as ZoneKind[];
                            if (e.target.checked && k !== "generic") next.push(k);
                            if (!next.length) next = ["generic"];
                            c.zones[i].kinds = next;
                            c.zones[i].kind = next[0];
                          })} />
                        <span className="swatch" style={{ background: ZONE_COLORS[k] }} /> {label}
                      </label>
                    );
                  })}
                </div>
              </div>
              <label className="field">Length (m)<input type="number" value={z.length_m ?? ""} placeholder="for density"
                onChange={(e) => update((c) => { c.zones[i].length_m = num(e.target.value); })} /></label>
              <label className="field">Queue from line
                <select value={z.stop_line ?? ""} onChange={(e) => update((c) => { c.zones[i].stop_line = e.target.value || null; })}>
                  <option value="">none</option>
                  {cfg.lines.map((l) => <option key={l.id} value={l.id}>{l.id}</option>)}
                </select>
              </label>
            </div>
          </div>
        ))}
      </div>

      <div className="card stack">
        <h3>Speed calibration</h3>
        <select value={calType} onChange={(e) => update((c) => {
          const v = e.target.value;
          c.speed.auto = v !== "none";
          if (v === "none" || v === "auto") c.calibration = null;
          else if (v === "gsd") c.calibration = { image_points: null, world_size_m: null, world_points: null, gsd_m_per_px: 0.05 };
          else c.calibration = { image_points: null, world_size_m: [7, 20], world_points: null, gsd_m_per_px: null };
        })}>
          <option value="auto">Automatic (drone telemetry, else car size)</option>
          <option value="homography">Road rectangle (measured, most accurate for fixed cameras)</option>
          <option value="gsd">Metres per pixel (straight-down drone)</option>
          <option value="none">Off (no speeds)</option>
        </select>
        {calType === "auto" && (
          <>
            {video.dji_telemetry ? (
              <>
                <GeometryReport geom={geom} />
                <label className="field">Height above the road
                  <select value={cfg.speed.height_source} onChange={(e) => update((c) => {
                    c.speed.height_source = e.target.value as any;
                  })}>
                    <option value="auto">Automatic: measured from drone movement, else barometric</option>
                    <option value="reference">From a known distance on the road (most exact)</option>
                    <option value="manual">Manual: road height vs take-off point</option>
                  </select>
                </label>
                {cfg.speed.height_source === "reference" && (
                  <div className="stack">
                    <div className="row">
                      <button onClick={startRef}>{cfg.speed.reference ? "Redraw reference" : "Draw reference on the frame"}</button>
                      <Field label="Its real length (m)" value={cfg.speed.reference?.length_m ?? null} step={0.05}
                        onChange={(v) => update((c) => { if (c.speed.reference && v) c.speed.reference.length_m = v; })} />
                    </div>
                    <span className="sub">Use something you have measured: a lane marking, a kerb segment, a parked bus.
                      Every distance, and so every speed, is scaled to match it.</span>
                  </div>
                )}
                {cfg.speed.height_source === "manual" && (
                  <Field label="Road height vs take-off (m)" value={cfg.speed.ground_offset_m} step={0.5}
                    hint="Positive if the road is higher than where the drone took off."
                    onChange={(v) => update((c) => { c.speed.ground_offset_m = v ?? 0; })} />
                )}
                <div className="sub">Tip: “Measure distance” on the frame checks any known length (a lane is about 3.5 m).</div>
              </>
            ) : (
              <div className="info">
                No drone telemetry in this video: speed is approximated from car sizes (rough, about ±25 %).
                For reliable speeds, use “Road rectangle”.
              </div>
            )}
          </>
        )}
        {calType === "homography" && (
          <>
            <div className="sub">
              {cal?.image_points?.length === 4
                ? "4 points set. Drag the yellow handles to adjust."
                : "Choose “Calibrate (4 points)” and click TL, TR, BR, BL of a rectangle on the road whose size you know."}
            </div>
            <div className="fields">
              <label className="field">Width (m)<input type="number" step="0.1" value={cal?.world_size_m?.[0] ?? ""}
                onChange={(e) => update((c) => { c.calibration!.world_size_m = [Number(e.target.value), c.calibration!.world_size_m?.[1] ?? 20]; })} /></label>
              <label className="field">Length (m)<input type="number" step="0.1" value={cal?.world_size_m?.[1] ?? ""}
                onChange={(e) => update((c) => { c.calibration!.world_size_m = [c.calibration!.world_size_m?.[0] ?? 7, Number(e.target.value)]; })} /></label>
            </div>
            <button disabled={cal?.image_points?.length !== 4} onClick={onPreview}>Bird's-eye check</button>
          </>
        )}
        {calType === "gsd" && (
          <label className="field">Metres per pixel
            <input type="number" step="0.001" value={cal?.gsd_m_per_px ?? ""} onChange={(e) => update((c) => { c.calibration!.gsd_m_per_px = Number(e.target.value); })} />
            <span className="sub">GSD = sensor width (mm) × altitude (m) ÷ (focal length (mm) × image width (px)). A car is about 4.5 m long.</span>
          </label>
        )}
      </div>
    </>
  );
}

function Field({ label, value, onChange, step = 1, hint }: { label: string; value: number | null | undefined; onChange: (v: number | null) => void; step?: number; hint?: string }) {
  return (
    <label className="field" title={hint}>
      {label}
      <input type="number" step={step} value={value ?? ""} onChange={(e) => onChange(num(e.target.value))} />
    </label>
  );
}

function Settings({ cfg, update, meta }: { cfg: CameraCfg; update: Upd; meta: Meta | null }) {
  const classes = useMemo(() => (meta?.canonical_classes ?? []).filter((c) => c !== "person"), [meta]);
  return (
    <>
      <div className="card stack">
        <h3>General</h3>
        <label className="field">Name<input value={cfg.name} onChange={(e) => update((c) => { c.name = e.target.value; })} /></label>
        {isLive(cfg) ? (
          <>
            <label className="row"><input type="checkbox" checked={!!cfg.source.autostart}
              onChange={(e) => update((c) => { c.source.autostart = e.target.checked; })} /> Start again automatically after a server restart</label>
            {cfg.source.stream && (
              <label className="field">Recording
                <select value={cfg.source.stream.transcode} onChange={(e) => update((c) => { c.source.stream!.transcode = e.target.value as any; })}>
                  <option value="auto">Normalise (recommended; fixes DJI timestamps and frame rate)</option>
                  <option value="copy">Copy as is (clean H.264 sources only)</option>
                  <option value="nvenc">Normalise on the GPU encoder (NVENC)</option>
                  <option value="x264">Normalise on the CPU (x264)</option>
                </select>
              </label>
            )}
          </>
        ) : (
          <>
            <label className="field">Video start time (wall clock, for time-of-day charts)
              <input type="datetime-local" step={1} value={cfg.start_time ? toLocalInput(cfg.start_time) : ""}
                onChange={(e) => update((c) => { c.start_time = e.target.value ? new Date(e.target.value).toISOString() : null; })} />
              <span className="sub">Empty = taken from the file’s metadata, else the processing time.</span>
            </label>
            <div className="fields">
              <Field label="Segment start (s)" value={cfg.source.start_s} step={0.5} onChange={(v) => update((c) => { c.source.start_s = v ?? 0; })} />
              <Field label="Segment end (s)" value={cfg.source.end_s} step={0.5} onChange={(v) => update((c) => { c.source.end_s = v; })} />
            </div>
          </>
        )}
      </div>

      <div className="card stack">
        <h3>Detection & tracking</h3>
        <label className="field">Model
          <select value={cfg.model.weights} onChange={(e) => update((c) => { c.model.weights = e.target.value; })}>
            {(meta?.weights ?? [cfg.model.weights]).map((w) => <option key={w}>{w}</option>)}
          </select>
          <span className="sub">A TensorRT .engine is built for one input size (see its name).</span>
        </label>
        <div className="fields">
          <label className="field">Input size
            <select value={cfg.model.imgsz} onChange={(e) => update((c) => { c.model.imgsz = Number(e.target.value); })}>
              {[640, 960, 1280].map((v) => <option key={v} value={v}>{v}</option>)}
            </select>
          </label>
          <Field label="Confidence" value={cfg.model.conf_default} step={0.01} onChange={(v) => update((c) => { c.model.conf_default = v ?? 0.3; })} />
          <label className="field">Tracker
            <select value={cfg.tracker.type} onChange={(e) => update((c) => { c.tracker.type = e.target.value; })}>
              <option value="bytetrack">ByteTrack</option><option value="botsort">BoT-SORT (moving camera)</option>
            </select>
          </label>
          <Field label="Keep lost track (s)" value={cfg.tracker.lost_track_seconds} step={0.1} onChange={(v) => update((c) => { c.tracker.lost_track_seconds = v ?? 1.5; })} />
        </div>
        <label className="row"><input type="checkbox" checked={cfg.model.suppress_riders} onChange={(e) => update((c) => { c.model.suppress_riders = e.target.checked; })} /> Ignore riders on two-wheelers (not pedestrians)</label>
        <div className="sub">Per-class confidence (empty = default)</div>
        <div className="fields">
          {classes.map((k) => (
            <Field key={k} label={k} value={cfg.model.conf_per_class[k]} step={0.01}
              onChange={(v) => update((c) => { if (v == null) delete c.model.conf_per_class[k]; else c.model.conf_per_class[k] = v; })} />
          ))}
        </div>
      </div>

      <div className="card stack">
        <h3>Speed & events</h3>
        <div className="fields">
          <Field label="Speed limit (km/h)" value={cfg.speed.limit_kmh} onChange={(v) => update((c) => { c.speed.limit_kmh = v ?? 60; })} />
          <Field label="Tolerance (km/h)" value={cfg.speed.tolerance_kmh} onChange={(v) => update((c) => { c.speed.tolerance_kmh = v ?? 5; })} />
          <Field label="Speed window (s)" value={cfg.speed.window_s} step={0.1} onChange={(v) => update((c) => { c.speed.window_s = v ?? 1; })} />
          <Field label="Stopped after (s)" value={cfg.events.stopped_seconds} onChange={(v) => update((c) => { c.events.stopped_seconds = v ?? 30; })} />
          <Field label="Congestion index" value={cfg.events.congestion_index} step={0.05} onChange={(v) => update((c) => { c.events.congestion_index = v ?? 0.6; })} />
          <Field label="… for N minutes" value={cfg.events.congestion_bins} onChange={(v) => update((c) => { c.events.congestion_bins = v ?? 3; })} />
        </div>
        <label className="row"><input type="checkbox" checked={cfg.events.enabled} onChange={(e) => update((c) => { c.events.enabled = e.target.checked; })} /> Detect events</label>
      </div>

      <div className="card stack">
        <h3>Day / night</h3>
        <label className="row"><input type="checkbox" checked={cfg.daynight.enabled} onChange={(e) => update((c) => { c.daynight.enabled = e.target.checked; })} /> Automatic day/night switching</label>
        <div className="fields">
          <label className="field">Measure in zone
            <select value={cfg.daynight.roi ?? ""} onChange={(e) => update((c) => { c.daynight.roi = e.target.value || null; })}>
              <option value="">whole frame</option>
              {cfg.zones.map((z) => <option key={z.id} value={z.id}>{z.id}</option>)}
            </select>
          </label>
          <Field label="Night below" value={cfg.daynight.night_below} onChange={(v) => update((c) => { c.daynight.night_below = v ?? 60; })} />
          <Field label="Day above" value={cfg.daynight.day_above} onChange={(v) => update((c) => { c.daynight.day_above = v ?? 80; })} />
          <Field label="Hold (s)" value={cfg.daynight.hold_s} onChange={(v) => update((c) => { c.daynight.hold_s = v ?? 30; })} />
          <Field label="Night confidence" value={cfg.daynight.night.conf_default} step={0.01} onChange={(v) => update((c) => { c.daynight.night.conf_default = v ?? 0.22; })} />
        </div>
        <label className="row"><input type="checkbox" checked={cfg.daynight.night.enhance} onChange={(e) => update((c) => { c.daynight.night.enhance = e.target.checked; })} /> Enhance night frames (CLAHE)</label>
      </div>

      <div className="card stack">
        <h3>Traffic analytics</h3>
        <div className="fields">
          <Field label="Free-flow speed (km/h)" value={cfg.analytics.free_flow_kmh} onChange={(v) => update((c) => { c.analytics.free_flow_kmh = v ?? 50; })} />
          <Field label="Queue below (km/h)" value={cfg.analytics.queue_speed_kmh} onChange={(v) => update((c) => { c.analytics.queue_speed_kmh = v ?? 5; })} />
        </div>
        <div className="sub">PCU factors (placeholders until IRC values are set)</div>
        <div className="fields">
          {classes.map((k) => (
            <Field key={k} label={k} value={cfg.analytics.pcu[k]} step={0.1}
              onChange={(v) => update((c) => { if (v == null) delete c.analytics.pcu[k]; else c.analytics.pcu[k] = v; })} />
          ))}
        </div>
        <label className="field">LOS v/c upper bounds A–E (comma separated)
          <input value={cfg.analytics.los_vc_bounds.join(", ")}
            onChange={(e) => update((c) => { c.analytics.los_vc_bounds = e.target.value.split(",").map((x) => Number(x.trim())).filter((x) => !Number.isNaN(x)); })} />
        </label>
      </div>
    </>
  );
}

function toLocalInput(iso: string) {
  const d = new Date(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

function GeometryReport({ geom }: { geom: any }) {
  if (!geom) return null;
  if (geom.loading) return <div className="sub">Checking speed geometry… (first time per video: about 15 s)</div>;
  if (geom.error) return <div className="error">{geom.error}</div>;
  const r = geom.report;
  if (!r) return <div className="info">{geom.note}</div>;
  const measured = String(r.height_source).startsWith("measured") || String(r.height_source).startsWith("from");
  return (
    <table className="geo">
      <tbody>
        <tr><td className="sub">Camera</td><td>{r.camera_model ?? "unknown"} · f {r.f_px} px</td></tr>
        <tr><td className="sub">Lens</td><td>{r.intrinsics}</td></tr>
        <tr><td className="sub">Height above road</td><td><b>{r.height_above_road_m} m</b>{r.ground_offset_m ? <span className="sub"> (barometer {r.rel_alt_m} m)</span> : null}</td></tr>
        <tr><td className="sub">Height source</td><td style={{ color: measured ? "#4cc38a" : "#fab219" }}>{measured ? "✓ " : "! "}{r.height_source}</td></tr>
      </tbody>
    </table>
  );
}
