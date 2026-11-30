import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, errorText, fmtTime, withKey } from "../api";
import { ClassLabel, ErrorBox, EVENT_LABEL, LevelChip, Modal, SeverityBadge } from "../components/ui";

export default function Events() {
  const [rows, setRows] = useState<any[]>([]);
  const [cams, setCams] = useState<{ id: string; name: string }[]>([]);
  const [cam, setCam] = useState("");
  const [type, setType] = useState("");
  const [openOnly, setOpenOnly] = useState(false);
  const [hideDayNight, setHideDayNight] = useState(true);
  const [level, setLevel] = useState("");
  const [snap, setSnap] = useState<{ img?: string; clip?: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    const q = new URLSearchParams();
    if (cam) q.set("camera", cam);
    if (type) q.set("type", type);
    if (openOnly) q.set("open_only", "true");
    api(`/api/events?${q}`).then(setRows).catch((e) => setError(errorText(e)));
  }, [cam, type, openOnly]);
  useEffect(() => {
    load();
  }, [load]);
  useEffect(() => {
    api("/api/cameras").then(setCams).catch(() => {});
  }, []);

  const ack = async (r: any) => {
    try {
      await api(`/api/events/${r.id}/ack?value=${!r.acknowledged}`, { method: "POST" });
      load();
    } catch (e) {
      setError(errorText(e));
    }
  };
  const camName = (id: string) => cams.find((c) => c.id === id)?.name ?? id;
  const shown = rows.filter((r) => !(hideDayNight && r.type === "daynight" && !type))
    .filter((r) => !level || (r.type === "congestion" && r.payload?.level === level)
      || (r.type === "congestion_cleared" && r.payload?.peak_level === level));

  return (
    <>
      <div className="page-head">
        <h1>Events</h1>
        <div className="grow" />
        <select value={cam} onChange={(e) => setCam(e.target.value)}>
          <option value="">All videos</option>
          {cams.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
        <select value={type} onChange={(e) => setType(e.target.value)}>
          <option value="">All types</option>
          {Object.entries(EVENT_LABEL).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <select value={level} onChange={(e) => setLevel(e.target.value)} title="Congestion level">
          <option value="">All levels</option>
          <option value="LOW">Congestion LOW</option>
          <option value="MEDIUM">Congestion MEDIUM</option>
          <option value="HIGH">Congestion HIGH</option>
        </select>
        <label className="row sub"><input type="checkbox" checked={openOnly} onChange={(e) => setOpenOnly(e.target.checked)} /> Open only</label>
        <label className="row sub"><input type="checkbox" checked={hideDayNight} onChange={(e) => setHideDayNight(e.target.checked)} /> Hide day/night</label>
      </div>
      <ErrorBox error={error} />
      <div className="card">
        {shown.length === 0 ? <div className="empty">No events match.</div> : (
          <table>
            <thead>
              <tr><th>Time</th><th>Video</th><th>Event</th><th>Vehicle</th><th>Details</th><th>Evidence</th><th /></tr>
            </thead>
            <tbody>
              {shown.map((r) => {
                const p = r.payload ?? {};
                return (
                  <tr key={r.id} style={{ opacity: r.acknowledged ? 0.55 : 1 }}>
                    <td className="sub">{fmtTime(r.ts)}</td>
                    <td><Link to={`/cameras/${r.camera_id}/analytics`}>{camName(r.camera_id)}</Link></td>
                    <td style={{ whiteSpace: "nowrap" }}><SeverityBadge severity={r.severity} label={EVENT_LABEL[r.type] ?? r.type} />
                      <LevelChip level={r.type === "congestion" ? p.level : r.type === "congestion_cleared" ? p.peak_level : undefined} /></td>
                    <td>{r.track_id != null ? <>#{r.track_id} {p.cls && <ClassLabel cls={p.cls} />}</> : "–"}</td>
                    <td className="sub">{details(r.type, p)}</td>
                    <td>
                      <div className="row" style={{ gap: 6 }}>
                        {p.snapshot ? (
                          <img src={withKey(`/api/files?path=${encodeURIComponent(p.snapshot)}`)} style={{ height: 44, borderRadius: 4, cursor: "zoom-in" }}
                            onClick={() => setSnap({ img: p.snapshot })} title="Photo" />
                        ) : !p.clip && "–"}
                        {p.clip && (
                          <button className="small" onClick={() => setSnap({ clip: p.clip, img: p.snapshot })}
                            title={`Video of the last ${p.clip_s ?? 10} seconds before the event`}>▶ Clip</button>
                        )}
                      </div>
                    </td>
                    <td><button className="small" onClick={() => ack(r)}>{r.acknowledged ? "Reopen" : "Acknowledge"}</button></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
      {snap && (
        <Modal title={snap.clip ? "Evidence: video before the event" : "Evidence"} onClose={() => setSnap(null)}>
          {snap.clip ? <EvidenceClip path={snap.clip} poster={snap.img} /> : (
            <img src={withKey(`/api/files?path=${encodeURIComponent(snap.img!)}`)} style={{ maxWidth: "80vw", maxHeight: "75vh", display: "block" }} />
          )}
          {snap.clip && snap.img && (
            <div className="row mt">
              <button className="small" onClick={() => setSnap({ img: snap.img })}>Show photo</button>
              <a className="btn small" href={withKey(`/api/files?path=${encodeURIComponent(snap.clip)}`)} download>Download clip</a>
            </div>
          )}
        </Modal>
      )}
    </>
  );
}

function details(type: string, p: any): string {
  switch (type) {
    case "overspeed": return `${p.kmh} km/h (limit ${p.limit_kmh}${p.peak_kmh ? `, peak ${p.peak_kmh}` : ""})`;
    case "wrong_way": return `line ${p.line_id}, direction ${p.direction}${p.kmh ? `, ${p.kmh.toFixed?.(0) ?? p.kmh} km/h` : ""}`;
    case "stopped": return `stopped ${p.stopped_s} s`;
    case "congestion": return p.level
      ? `${p.vehicles} vehicles stuck, jammed ${fmtS(p.duration_s)} so far${p.median_kmh != null ? ` · median ${p.median_kmh} km/h` : ""} · area #${p.jam_id}`
      : `line ${p.line_id}, index ${p.congestion_index}`;
    case "congestion_cleared": return `${String(p.reason ?? "").startsWith("still") ? "lasted" : "cleared after"} ${fmtS(p.duration_s)} · peak ${p.peak_level}, ${p.peak_vehicles} vehicles · area #${p.jam_id}${p.reason ? ` (${p.reason})` : ""}`;
    case "pedestrian_on_carriageway": return p.how ? `${p.how} for ${p.seconds} s (found automatically)` : "in a carriageway zone";
    case "daynight": return `${p.state}${p.initial ? " (start)" : ""}, brightness ${p.brightness}`;
    case "health": return p.reason ?? "";
    case "stream_down": return `no video for ${p.no_frames_s ?? "?"} s${p.reason ? ` · ${p.reason}` : ""}`;
    case "stream_up": return `back after ${p.down_s ?? "?"} s`;
    case "stream_gap": return `${p.gap_s ?? "?"} s gap`;
    case "data_loss": return `${p.rows_lost ?? "?"} rows not stored`;
    default: return "";
  }
}

const fmtS = (s: number) => (s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.round(s)} s`);

/** Congestion clip: written in the background a few seconds after the event. */
function EvidenceClip({ path, poster }: { path: string; poster?: string }) {
  const [failed, setFailed] = useState(false);
  if (failed)
    return <div className="empty" style={{ minWidth: 420 }}>The clip is still being prepared. Try again in a few seconds.</div>;
  return (
    <video controls autoPlay muted playsInline style={{ maxWidth: "80vw", maxHeight: "75vh", display: "block" }}
      poster={poster ? withKey(`/api/files?path=${encodeURIComponent(poster)}`) : undefined}
      src={withKey(`/api/files?path=${encodeURIComponent(path)}`)} onError={() => setFailed(true)} />
  );
}
