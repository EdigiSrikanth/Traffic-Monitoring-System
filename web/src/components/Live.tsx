// Live camera pieces: stream health, publish (push) URLs, copyable fields.
import { useState } from "react";
import { PushUrls, StreamStatus, api, errorText, fmtDur } from "../api";
import { STATUS } from "../colors";
import { ErrorBox } from "./ui";

const STATE: Record<string, { c: string; label: string }> = {
  live: { c: STATUS.good, label: "Receiving video" },
  connecting: { c: STATUS.warning, label: "Connecting…" },
  reconnecting: { c: STATUS.warning, label: "Reconnecting…" },
  waiting: { c: STATUS.serious, label: "No video (retrying)" },
  disk_full: { c: STATUS.critical, label: "Disk full: recording paused" },
  starting: { c: STATUS.warning, label: "Starting…" },
  stopped: { c: "#8f8e86", label: "Not recording" },
};

export function CopyField({ label, value, secret }: { label: string; value: string; secret?: boolean }) {
  const [shown, setShown] = useState(!secret);
  const [done, setDone] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
    } catch {                                    // non-HTTPS pages: select for manual copy
      const ta = document.createElement("textarea");
      ta.value = value;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setDone(true);
    setTimeout(() => setDone(false), 1500);
  };
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="sub">{label}</div>
      <div className="row" style={{ gap: 6 }}>
        <input readOnly value={shown ? value : "•".repeat(Math.min(24, value.length))} style={{ flex: 1, fontFamily: "monospace", fontSize: 12 }}
          onFocus={(e) => shown && e.currentTarget.select()} />
        {secret && <button className="small" onClick={() => setShown((x) => !x)}>{shown ? "Hide" : "Show"}</button>}
        <button className="small" onClick={copy}>{done ? "Copied" : "Copy"}</button>
      </div>
    </div>
  );
}

export function PushPanel({ cam, push, onRotated }: { cam: string; push: PushUrls; onRotated?: (p: PushUrls) => void }) {
  const [err, setErr] = useState<string | null>(null);
  const rotate = async () => {
    if (!confirm("Make a new key? Devices using the old one can no longer start publishing.")) return;
    try {
      const r = await api<{ push: PushUrls }>(`/api/cameras/${cam}/stream/key`, { method: "POST" });
      onRotated?.(r.push);
    } catch (e) {
      setErr(errorText(e));
    }
  };
  return (
    <div className="stack">
      <div className="sub">
        Publish to these addresses. <b>DJI Pilot / DJI Fly</b>: Live streaming → Custom RTMP, paste the RTMP URL.
        <b> OBS</b>: Settings → Stream → Custom, use Server + Stream key.
      </div>
      <CopyField label="RTMP URL (DJI apps, encoders)" value={push.rtmp} secret />
      <div className="grid g2" style={{ gap: 10 }}>
        <CopyField label="OBS server" value={push.rtmp_server} />
        <CopyField label="OBS stream key" value={push.rtmp_stream_key} secret />
      </div>
      <CopyField label="RTSP (publish)" value={push.rtsp} secret />
      <CopyField label="SRT" value={push.srt} secret />
      <div className="row">
        <button className="small" onClick={rotate}>New key</button>
        <span className="sub">The key is part of every URL above; keep it private.</span>
      </div>
      <ErrorBox error={err} />
    </div>
  );
}

export function StreamHealth({ st, lagS }: { st: StreamStatus | null; lagS?: number | null }) {
  if (!st) return null;
  const s = STATE[st.status.state] ?? { c: "#8f8e86", label: st.status.state };
  const since = st.status.since ? Date.now() / 1000 - st.status.since : null;
  return (
    <div className="card">
      <h2>Stream</h2>
      <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
        <span className="badge" style={{ borderColor: s.c + "88" }}><span style={{ color: s.c }}>●</span>{s.label}</span>
        <span className="sub">{st.mode === "push" ? "push" : "pull"} · {st.protocol ?? "?"}</span>
        {since != null && <span className="sub">for {fmtDur(since)}</span>}
        {(st.status.reconnects ?? 0) > 0 && <span className="sub">{st.status.reconnects} reconnects</span>}
        {lagS != null && lagS > 0.5 && <span className="sub">AI {lagS.toFixed(1)} s behind</span>}
      </div>
      {st.url && <div className="sub mt" style={{ wordBreak: "break-all" }}>{st.url}</div>}
      {st.status.last_error && st.status.state !== "live" && (
        <div className="sub mt" style={{ color: STATUS.serious, wordBreak: "break-word" }}>{st.status.last_error}</div>
      )}
    </div>
  );
}
