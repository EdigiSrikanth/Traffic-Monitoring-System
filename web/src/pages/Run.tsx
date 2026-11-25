import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { CameraRow, Progress, PushUrls, Session, StreamStatus, api, errorText, fmtDur, fmtNum, isLive, wsUrl } from "../api";
import { sortClasses } from "../colors";
import { PushPanel, StreamHealth } from "../components/Live";
import OverlayPlayer from "../components/OverlayPlayer";
import { ClassLabel, ErrorBox, EVENT_LABEL, ProgressBar, StatusBadge, Tile } from "../components/ui";

interface LiveMsg {
  ts: string; state: string;
  counts: Record<string, { in: Record<string, number>; out: Record<string, number> }>;
  active: { id: number; cls: string; kmh: number | null }[];
  events: { type: string; track_id: number | null; [k: string]: any }[];
}

const ACTIVE = ["running", "queued", "preparing", "restarting"];

export default function Run() {
  const { id = "" } = useParams();
  const [row, setRow] = useState<CameraRow | null>(null);
  const [prog, setProg] = useState<Progress | null>(null);
  const [live, setLive] = useState<LiveMsg | null>(null);
  const [feed, setFeed] = useState<{ t: string; e: any }[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [log, setLog] = useState<string | null>(null);
  const [stream, setStream] = useState<StreamStatus | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [sid, setSid] = useState<string | null>(null);        // null = newest session
  const [push, setPush] = useState<PushUrls | null>(null);
  const prevStatus = useRef<string | null>(null);

  const load = useCallback(() => api<CameraRow>(`/api/cameras/${id}`).then((r) => {
    setRow(r);
    if (r.progress) setProg(r.progress);
  }).catch((e) => setError(errorText(e))), [id]);
  useEffect(() => {
    load();
  }, [load]);

  // live cameras: stream health + recorded sessions, refreshed while it runs
  const live_ = isLive(row?.config);
  useEffect(() => {
    if (!live_) return;
    let dead = false;
    const get = () => {
      api<StreamStatus>(`/api/cameras/${id}/stream`).then((x) => {
        if (dead) return;
        setStream(x);
        if (x.push) setPush(x.push);
      }).catch(() => {});
      api<Session[]>(`/api/cameras/${id}/sessions`).then((x) => { if (!dead) setSessions(x); }).catch(() => {});
    };
    get();
    const iv = window.setInterval(get, 2000);
    return () => { dead = true; clearInterval(iv); };
  }, [id, live_]);

  // live socket: counts, active tracks, events, progress
  useEffect(() => {
    let ws: WebSocket, retry: number, closed = false;
    const connect = () => {
      ws = new WebSocket(wsUrl(`/ws/live/${id}`));
      ws.onmessage = (ev) => {
        const m = JSON.parse(ev.data);
        if (m.kind === "live") {
          setLive(m);
          if (m.events?.length)
            setFeed((f) => [...m.events.map((e: any) => ({ t: m.ts, e })), ...f].slice(0, 100));
        } else if (m.kind === "progress") {
          if (m.progress) setProg(m.progress);
          if (m.status && m.status !== prevStatus.current) {
            prevStatus.current = m.status;
            load();
          }
        }
      };
      ws.onclose = () => {
        if (!closed) retry = window.setTimeout(connect, 2000);
      };
    };
    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      ws?.close();
    };
  }, [id, load]);

  const start = async () => {
    setError(null);
    setFeed([]);
    setLive(null);
    try {
      await api(`/api/cameras/${id}/start`, { method: "POST", json: {} });
      load();
    } catch (e) {
      setError(errorText(e));
    }
  };
  const stop = async () => {
    try {
      await api(`/api/cameras/${id}/stop`, { method: "POST" });
      load();
    } catch (e) {
      setError(errorText(e));
    }
  };
  const showLog = async () => setLog(await api<string>(`/api/cameras/${id}/log`));

  if (!row) return error ? <ErrorBox error={error} /> : <div className="empty">Loading…</div>;
  const cfg = row.config!;
  const running = ACTIVE.includes(row.status);
  const liveCam = isLive(cfg);
  const session = liveCam ? (sid ?? sessions[0]?.session ?? null) : null;
  const lag = (prog as any)?.stream?.lag_s as number | undefined;
  const lr = row.last_run;
  const frac = prog?.total ? prog.frames / prog.total : 0;

  return (
    <>
      <div className="page-head">
        <div>
          <h1>{row.name}</h1>
          <div className="sub">
            {liveCam ? `Live ${cfg.source.stream?.protocol ?? ""}` : "Processing"} · {cfg.lines.length} lines · {cfg.zones.length} zones · speed{" "}
            {cfg.calibration ? "calibrated" : !cfg.speed.auto ? "off" : (row.meta as any)?.dji_telemetry ? "from DJI telemetry" : "approximate (car size)"}
          </div>
        </div>
        <StatusBadge status={row.status} />
        <div className="grow" />
        {running ? (
          <button className="danger" onClick={stop}>Stop</button>
        ) : liveCam ? (
          <button className="primary" onClick={start}>Go live</button>
        ) : (
          <button className="primary" onClick={start}>{lr ? "Process again" : "Start processing"}</button>
        )}
        <Link className="btn" to={`/cameras/${id}/setup`}>Setup</Link>
        <Link className="btn" to={`/cameras/${id}/analytics`}>Analytics</Link>
      </div>
      <ErrorBox error={error} />
      {cfg.lines.length === 0 && !running && (
        <div className="info">No count lines yet. Draw them in Setup to get counts, flow and speeds per line.</div>
      )}

      {liveCam && cfg.source.stream?.mode === "push" && push && !running && (
        <div className="card mt">
          <h2>Publish to this camera</h2>
          <PushPanel cam={id} push={push} onRotated={setPush} />
        </div>
      )}
      {liveCam && !cfg.calibration && cfg.speed.auto && (
        <div className="info mt">
          Live streams carry no DJI flight telemetry, so speeds use the car-size scale (about ±25 %).
          For accurate speeds, calibrate in Setup (road rectangle or metres per pixel).
        </div>
      )}

      {liveCam && running && prog && (
        <div className="card mt">
          <div className="row">
            <b>{prog.state === "finalizing" ? "Finishing up…" : "Analysing live"}</b>
            <span className="sub">
              {prog.frames} frames · stream time {fmtNum(prog.video_ts)} s · {prog.fps} FPS
              {lag != null ? ` · ${fmtNum(lag, 1)} s behind the recording` : ""}
            </span>
          </div>
        </div>
      )}

      {!liveCam && (running || (prog && prog.state !== "done")) && prog && (
        <div className="card mt">
          <div className="row" style={{ marginBottom: 8 }}>
            <b>{prog.state === "finalizing" ? "Finishing up…" : `${Math.round(frac * 100)}%`}</b>
            <span className="sub">
              frame {prog.frames}/{prog.total ?? "?"} · video time {fmtNum(prog.video_ts)} s · {prog.fps} FPS · elapsed {fmtDur(prog.elapsed_s)} · ETA {fmtDur(prog.eta_s)}
            </span>
          </div>
          <ProgressBar value={frac} />
        </div>
      )}

      <div className="grid g2 mt" style={{ gridTemplateColumns: "minmax(0, 3fr) minmax(0, 2fr)" }}>
        <div className="card">
          {liveCam && sessions.length > 1 && (
            <div className="row" style={{ marginBottom: 8 }}>
              <span className="sub">Recording</span>
              <select value={session ?? ""} onChange={(e) => setSid(e.target.value || null)}>
                {sessions.map((x, i) => (
                  <option key={x.session} value={i === 0 ? "" : x.session}>
                    {new Date(x.created * 1000).toLocaleString()} · {fmtDur(x.duration_s)}{x.ended ? "" : " · live"}
                    {x.runs > 1 ? ` · ${x.runs - 1} reconnects` : ""}
                  </option>
                ))}
              </select>
            </div>
          )}
          {liveCam && !session ? (
            <div className="empty">{running ? "Connecting to the stream…" : "Press Go live to start recording and analysing this stream."}</div>
          ) : (
            <OverlayPlayer cam={id} name={row.name} running={running} version={lr?.finished_at ?? ""} session={session} />
          )}
        </div>
        <div className="stack">
          {liveCam && <StreamHealth st={stream} lagS={running ? lag : null} />}
          <Counts live={live} lr={lr} running={running} cfg={cfg} />
          {running && live && <Active live={live} />}
          <div className="card">
            <h2>Events</h2>
            {feed.length === 0 ? (
              <div className="sub">{running ? "Events appear here as they happen." : <>See <Link to="/events">Events</Link> for this video’s history.</>}</div>
            ) : (
              <div className="feed">
                <table>
                  <tbody>
                    {feed.map((f, i) => (
                      <tr key={i}>
                        <td className="sub">{new Date(f.t).toLocaleTimeString()}</td>
                        <td>{EVENT_LABEL[f.e.type] ?? f.e.type}</td>
                        <td className="sub">
                          {f.e.track_id != null && `#${f.e.track_id} `}
                          {f.e.cls ?? ""} {f.e.kmh != null ? `${f.e.kmh} km/h` : ""} {f.e.state ?? ""}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>

      {!running && lr && (
        <div className="card mt">
          <h2>Last run</h2>
          {lr.error && <ErrorBox error={lr.error} />}
          <div className="grid g6">
            <Tile label="Result" value={lr.state} />
            <Tile label="Frames" value={lr.frames ?? "–"} />
            <Tile label="Processing speed" value={fmtNum(lr.processing_fps)} unit="FPS" note={`source ${fmtNum(lr.source_fps, 2)} FPS`} />
            <Tile label="Vehicles tracked" value={lr.vehicles_finalised ?? "–"} />
            <Tile label="Events" value={Object.values(lr.events ?? {}).reduce((a: number, b: any) => a + b, 0)} />
            <Tile label="Turning movements" value={Object.keys(lr.od_matrix ?? {}).length} unit="pairs" />
          </div>
          {lr.speed_note && <div className="sub mt">Speed source: {lr.speed_note}</div>}
          <div className="row mt">
            <Link className="btn primary" to={`/cameras/${id}/analytics`}>Open analytics</Link>
            <button onClick={showLog}>Show processing log</button>
          </div>
          {log !== null && <pre className="log mt">{log || "(empty)"}</pre>}
        </div>
      )}
    </>
  );
}

function Counts({ live, lr, running, cfg }: { live: LiveMsg | null; lr: any; running: boolean; cfg: any }) {
  // during a run: live per-class counts; after: the last run's totals
  const counts: Record<string, { in: Record<string, number>; out: Record<string, number> }> | null =
    running ? live?.counts ?? null : lr?.lines ?? null;
  return (
    <div className="card">
      <h2>{running ? "Line counts (live)" : "Line counts"}</h2>
      {!counts || Object.keys(counts).length === 0 ? (
        <div className="sub">{running ? "Waiting for the first crossings…" : "No counts yet."}</div>
      ) : (
        <table>
          <thead>
            <tr><th>Line</th><th>Direction</th><th>By class</th><th className="num">Total</th></tr>
          </thead>
          <tbody>
            {Object.entries(counts).flatMap(([line, c]) =>
              (["in", "out"] as const).map((d) => {
                const lc = cfg.lines.find((l: any) => l.id === line);
                const by = c[d] ?? {};
                const total = Object.values(by).reduce((a, b) => a + b, 0);
                return (
                  <tr key={line + d}>
                    <td>{line}</td>
                    <td className="sub">{lc ? (d === "in" ? lc.in_direction_label : lc.out_direction_label) : d}</td>
                    <td>
                      <div className="row" style={{ gap: 10 }}>
                        {sortClasses(Object.keys(by)).map((k) => (
                          <span key={k}><ClassLabel cls={k} /> {by[k]}</span>
                        ))}
                      </div>
                    </td>
                    <td className="num"><b>{total}</b></td>
                  </tr>
                );
              }))}
          </tbody>
        </table>
      )}
    </div>
  );
}

function Active({ live }: { live: LiveMsg }) {
  const rows = [...live.active].filter((a) => a.cls !== "person").sort((a, b) => (b.kmh ?? -1) - (a.kmh ?? -1)).slice(0, 10);
  return (
    <div className="card">
      <h2>On screen now ({live.active.length})</h2>
      <table>
        <thead><tr><th>Track</th><th>Class</th><th className="num">Speed (km/h)</th></tr></thead>
        <tbody>
          {rows.map((a) => (
            <tr key={a.id}><td>#{a.id}</td><td><ClassLabel cls={a.cls} /></td><td className="num">{fmtNum(a.kmh)}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
