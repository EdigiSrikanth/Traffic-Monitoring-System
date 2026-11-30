import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { CameraRow, PushUrls, api, errorText, fmtBytes, fmtDur, fmtTime, keyStore } from "../api";
import { PushPanel } from "../components/Live";
import { ErrorBox, ProgressBar, StatusBadge } from "../components/ui";

const ACTIVE = ["running", "queued", "preparing", "restarting"];

export default function Cameras() {
  const [rows, setRows] = useState<CameraRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const nav = useNavigate();

  const load = useCallback(() => api<CameraRow[]>("/api/cameras").then(setRows).catch((e) => setError(errorText(e))), []);
  useEffect(() => {
    load();
  }, [load]);
  useEffect(() => {
    if (!rows?.some((r) => ACTIVE.includes(r.status))) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [rows, load]);

  const remove = async (r: CameraRow) => {
    if (!confirm(`Delete "${r.name}" and all its results?`)) return;
    try {
      await api(`/api/cameras/${r.id}`, { method: "DELETE" });
      load();
    } catch (e) {
      setError(errorText(e));
    }
  };

  return (
    <>
      <div className="page-head">
        <h1>Videos</h1>
        <div className="grow" />
      </div>
      <div className="grid g2">
        {/* processed automatically after upload: open the video to watch it; else Setup */}
        <Upload onDone={(id, auto) => nav(`/cameras/${id}/${auto ? "run" : "setup"}`)} />
        <Library onDone={(id, auto) => nav(`/cameras/${id}/${auto ? "run" : "setup"}`)} />
      </div>
      <LiveStream onDone={(id) => nav(`/cameras/${id}/setup`)} onCreated={load} />
      <ErrorBox error={error} />
      <div className="card mt">
        <h2>All videos</h2>
        {rows === null ? (
          <div className="empty">Loading…</div>
        ) : rows.length === 0 ? (
          <div className="empty">No videos yet. Upload one above.</div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Name</th><th>Video</th><th>Status</th><th className="num">Vehicles</th>
                <th className="num">Lines</th><th>Last run</th><th />
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const m: any = r.meta ?? {};
                const lr = r.last_run;
                const p = r.progress;
                return (
                  <tr key={r.id}>
                    <td>
                      <Link to={`/cameras/${r.id}/setup`}>{r.name}</Link>
                      <div className="sub">{r.id}</div>
                    </td>
                    <td className="sub">
                      {m.live ? (
                        <>
                          <span className="badge" style={{ borderColor: "#e5484d88" }}><span style={{ color: "#e5484d" }}>●</span>Live {m.protocol ?? ""}</span>
                          {m.width ? <div>{m.width}×{m.height} · {m.fps} fps{m.fps_bogus ? " (normalised)" : ""}</div> : null}
                        </>
                      ) : m.width ? `${m.width}×${m.height} · ${m.fps} fps · ${fmtDur(m.duration_s)} · ${fmtBytes(m.size_bytes)}` : "–"}
                      {m.vfr_converted && <div>converted to constant frame rate</div>}
                    </td>
                    <td style={{ minWidth: 150 }}>
                      <StatusBadge status={r.status} />
                      {p && ACTIVE.includes(r.status) && p.total ? (
                        <div style={{ marginTop: 6 }}>
                          <ProgressBar value={p.frames / p.total} />
                          <div className="sub">{Math.round((100 * p.frames) / p.total)}% · {p.fps} FPS</div>
                        </div>
                      ) : null}
                    </td>
                    <td className="num">{lr?.vehicles_finalised ?? "–"}</td>
                    <td className="num">{lr?.lines ? Object.keys(lr.lines).length : "–"}</td>
                    <td className="sub">{lr?.finished_at ? fmtTime(lr.finished_at) : "–"}</td>
                    <td>
                      <div className="row" style={{ justifyContent: "flex-end" }}>
                        <Link className="btn" to={`/cameras/${r.id}/setup`}>Setup</Link>
                        <Link className="btn" to={`/cameras/${r.id}/run`}>Run</Link>
                        <Link className="btn" to={`/cameras/${r.id}/analytics`}>Analytics</Link>
                        <button className="danger" onClick={() => remove(r)} disabled={ACTIVE.includes(r.status)}>Delete</button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}

function Upload({ onDone }: { onDone: (id: string, auto: boolean) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [pct, setPct] = useState<number | null>(null);
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pick = (f: File | undefined) => {
    if (!f) return;
    setFile(f);
    setName(f.name.replace(/\.[^.]+$/, ""));
  };

  const send = () => {
    if (!file) return;
    setError(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/videos");
    xhr.setRequestHeader("x-api-key", keyStore.get());
    xhr.upload.onprogress = (e) => e.lengthComputable && setPct(e.loaded / e.total);
    xhr.onload = () => {
      setPct(null);
      if (xhr.status === 200) { const r = JSON.parse(xhr.responseText); onDone(r.id, !!r.auto_process); }
      else {
        try {
          setError(JSON.parse(xhr.responseText).detail);
        } catch {
          setError(`upload failed (${xhr.status})`);
        }
      }
    };
    xhr.onerror = () => {
      setPct(null);
      setError("upload failed (network)");
    };
    setPct(0);
    xhr.send(fd);
  };

  return (
    <div className="card stack">
      <h2>Upload a video</h2>
      <label
        className={`dropzone ${over ? "over" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          pick(e.dataTransfer.files[0]);
        }}
      >
        <input type="file" accept="video/*,.mp4,.mov,.mkv,.avi,.ts" hidden onChange={(e) => pick(e.target.files?.[0])} />
        {file ? (
          <>
            <b>{file.name}</b> · {fmtBytes(file.size)}
          </>
        ) : (
          <>Drop a video here, or click to choose (MP4, MOV, MKV, AVI)</>
        )}
      </label>
      <div className="row">
        <input style={{ flex: 1 }} placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="primary" disabled={!file || pct !== null} onClick={send}>
          {pct === null ? "Upload" : `Uploading ${Math.round(pct * 100)}%`}
        </button>
      </div>
      {pct !== null && <ProgressBar value={pct} />}
      <ErrorBox error={error} />
      <div className="sub">Variable-frame-rate videos (phones) are converted to constant frame rate automatically, so speeds stay correct.</div>
    </div>
  );
}

function Library({ onDone }: { onDone: (id: string, auto: boolean) => void }) {
  const [items, setItems] = useState<{ path: string; name: string; size_bytes: number }[]>([]);
  const [sel, setSel] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api("/api/library").then((x) => {
      setItems(x);
      if (x.length) setSel(x[0].path);
    }).catch((e) => setError(errorText(e)));
  }, []);
  const add = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await api("/api/videos/register", { method: "POST", json: { path: sel } });
      onDone(r.id, !!r.auto_process);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="card stack">
      <h2>Use a video already on the server</h2>
      <div className="sub">Files under traffic-ai/samples/ (no upload needed for large drone clips).</div>
      <select value={sel} onChange={(e) => setSel(e.target.value)} disabled={!items.length}>
        {items.map((i) => (
          <option key={i.path} value={i.path}>
            {i.path.replace(/^samples\//, "")} · {fmtBytes(i.size_bytes)}
          </option>
        ))}
      </select>
      <div className="row">
        <button className="primary" disabled={!sel || busy} onClick={add}>{busy ? "Adding…" : "Add video"}</button>
      </div>
      <ErrorBox error={error} />
    </div>
  );
}

function LiveStream({ onDone, onCreated }: { onDone: (id: string) => void; onCreated: () => void }) {
  const [mode, setMode] = useState<"pull" | "push">("pull");
  const [name, setName] = useState("");
  const [url, setUrl] = useState("");
  const [transport, setTransport] = useState<"tcp" | "udp">("tcp");
  const [transcode, setTranscode] = useState("auto");
  const [busy, setBusy] = useState<"test" | "add" | null>(null);
  const [probe, setProbe] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<{ id: string; push: PushUrls } | null>(null);

  const proto = (() => {
    const s = url.split("://")[0].toLowerCase();
    if (!url.includes("://")) return null;
    if (s.startsWith("http")) return url.toLowerCase().includes(".m3u8") ? "HLS" : url.toLowerCase().includes(".flv") ? "HTTP-FLV" : s.toUpperCase();
    return s.toUpperCase();
  })();

  const test = async () => {
    setBusy("test"); setError(null); setProbe(null);
    try {
      setProbe(await api("/api/streams/test", { method: "POST", json: { url, transport } }));
    } catch (e) { setError(errorText(e)); } finally { setBusy(null); }
  };
  const add = async () => {
    setBusy("add"); setError(null);
    try {
      const r = await api<{ id: string; push?: PushUrls }>("/api/streams", { method: "POST",
        json: { name, mode, url: mode === "pull" ? url : null, transport, transcode } });
      onCreated();
      if (r.push) setCreated({ id: r.id, push: r.push });
      else onDone(r.id);
    } catch (e) { setError(errorText(e)); } finally { setBusy(null); }
  };

  return (
    <div className="card stack mt">
      <div className="row">
        <h2 style={{ margin: 0, flex: 1 }}>Add a live stream</h2>
        <div className="seg" role="group">
          <button className={mode === "pull" ? "on" : ""} onClick={() => { setMode("pull"); setCreated(null); }}>Camera URL (pull)</button>
          <button className={mode === "push" ? "on" : ""} onClick={() => { setMode("push"); setProbe(null); }}>Drone / encoder sends to us (push)</button>
        </div>
      </div>
      {created ? (
        <>
          <div className="info">Live camera created. Set up the publisher with these details, then press <b>Go live</b>.</div>
          <PushPanel cam={created.id} push={created.push} onRotated={(p) => setCreated({ ...created, push: p })} />
          <div className="row">
            <button className="primary" onClick={() => onDone(created.id)}>Continue to Setup</button>
            <button onClick={() => { setCreated(null); setName(""); }}>Add another</button>
          </div>
        </>
      ) : (
        <>
          <div className="row">
            <input style={{ flex: 1 }} placeholder="Name (e.g. Junction 4 drone)" value={name} onChange={(e) => setName(e.target.value)} />
            {mode === "pull" && (
              <select value={transport} onChange={(e) => setTransport(e.target.value as any)} title="RTSP transport">
                <option value="tcp">RTSP over TCP</option><option value="udp">RTSP over UDP</option>
              </select>
            )}
            <select value={transcode} onChange={(e) => setTranscode(e.target.value)} title="How the stream is recorded">
              <option value="auto">Normalise (recommended, fixes DJI streams)</option>
              <option value="copy">Copy as is (clean H.264 only)</option>
            </select>
          </div>
          {mode === "pull" ? (
            <>
              <div className="row">
                <input style={{ flex: 1, fontFamily: "monospace" }} value={url} onChange={(e) => { setUrl(e.target.value); setProbe(null); }}
                  placeholder="rtsp://user:pass@camera/stream · rtmp://server/live/key · http://server/live/x.flv · https://…/index.m3u8 · srt://… · udp://…" />
                {proto && <span className="badge">{proto}</span>}
                <button onClick={test} disabled={!url || busy !== null}>{busy === "test" ? "Testing…" : "Test connection"}</button>
                <button className="primary" onClick={add} disabled={!url || busy !== null}>{busy === "add" ? "Adding…" : "Add stream"}</button>
              </div>
              {probe && (
                <div className="sub">
                  ✓ {probe.protocol} · {probe.codec} · {probe.width}×{probe.height} ·{" "}
                  {probe.fps_bogus ? `reports ${probe.fps_reported ?? "?"} fps (will be normalised)` : `${probe.fps} fps`}
                </div>
              )}
              <div className="sub">The password in the URL is stored encrypted and never shown again. Addresses on this server itself are refused.</div>
            </>
          ) : (
            <div className="row">
              <div className="sub" style={{ flex: 1 }}>
                You get RTMP, RTSP and SRT addresses with a private key for DJI Pilot / Fly (custom RTMP), OBS or a hardware encoder.
              </div>
              <button className="primary" onClick={add} disabled={busy !== null}>{busy === "add" ? "Creating…" : "Create push camera"}</button>
            </div>
          )}
        </>
      )}
      <ErrorBox error={error} />
    </div>
  );
}
