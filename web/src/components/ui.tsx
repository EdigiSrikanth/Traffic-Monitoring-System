import { ReactNode, useEffect } from "react";
import { STATUS, classColor } from "../colors";

const STATUS_STYLE: Record<string, { c: string; label: string; icon: string }> = {
  idle: { c: "#8f8e86", label: "Not run", icon: "○" },
  stopped: { c: "#8f8e86", label: "Stopped", icon: "■" },
  interrupted: { c: STATUS.serious, label: "Interrupted", icon: "!" },
  queued: { c: STATUS.warning, label: "Queued", icon: "…" },
  preparing: { c: STATUS.warning, label: "Converting", icon: "…" },
  running: { c: "#3987e5", label: "Processing", icon: "▶" },
  restarting: { c: STATUS.warning, label: "Restarting", icon: "↻" },
  done: { c: STATUS.good, label: "Done", icon: "✓" },
  failed: { c: STATUS.critical, label: "Failed", icon: "✕" },
};

export function StatusBadge({ status }: { status: string }) {
  const s = STATUS_STYLE[status] ?? { c: "#8f8e86", label: status, icon: "•" };
  return (
    <span className="badge" style={{ borderColor: s.c + "88" }}>
      <span style={{ color: s.c }}>{s.icon}</span>
      {s.label}
    </span>
  );
}

const SEV: Record<string, { c: string; icon: string }> = {
  critical: { c: STATUS.critical, icon: "✕" },
  warning: { c: STATUS.warning, icon: "▲" },
  info: { c: "#8f8e86", icon: "i" },
};

export function SeverityBadge({ severity, label }: { severity: string; label: string }) {
  const s = SEV[severity] ?? SEV.info;
  return (
    <span className="badge" style={{ borderColor: s.c + "88" }}>
      <span style={{ color: s.c, fontWeight: 700 }}>{s.icon}</span>
      {label}
    </span>
  );
}

export const ClassLabel = ({ cls }: { cls: string }) => (
  <span style={{ whiteSpace: "nowrap" }}>
    <span className="swatch" style={{ background: classColor(cls) }} />
    {cls}
  </span>
);

export function Tile({ label, value, unit, note }: { label: string; value: ReactNode; unit?: string; note?: ReactNode }) {
  return (
    <div className="tile">
      <div className="label">{label}</div>
      <div className="value">
        {value}
        {unit && <span className="unit">{unit}</span>}
      </div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}

export function ProgressBar({ value }: { value: number }) {
  return (
    <div className="progress">
      <div style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} />
    </div>
  );
}

export function Modal({ onClose, children, title }: { onClose: () => void; children: ReactNode; title?: string }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="row" style={{ marginBottom: 10 }}>
          <h2 style={{ margin: 0, flex: 1 }}>{title}</h2>
          <button className="small" onClick={onClose}>Close</button>
        </div>
        {children}
      </div>
    </div>
  );
}

export const ErrorBox = ({ error }: { error: string | null }) => (error ? <div className="error">{error}</div> : null);

export const EVENT_LABEL: Record<string, string> = {
  overspeed: "Overspeed", wrong_way: "Wrong way", stopped: "Stopped vehicle", congestion: "Congestion",
  pedestrian_on_carriageway: "Pedestrian on road", health: "Camera health", daynight: "Day / night",
  stream_down: "Stream down", stream_up: "Stream back", stream_gap: "Stream gap (tracking restarted)",
  data_loss: "Data not stored", congestion_cleared: "Congestion cleared",
};

/** Congestion levels: how long an area has stayed jammed. */
export const LEVEL_COLOR: Record<string, string> = { LOW: "#fab219", MEDIUM: "#ec835a", HIGH: "#d03b3b" };

export function LevelChip({ level }: { level?: string }) {
  if (!level) return null;
  const c = LEVEL_COLOR[level] ?? "#8f8e86";
  return (
    <span className="badge" style={{ borderColor: c, color: c, fontWeight: 700, marginLeft: 6 }}>{level}</span>
  );
}
