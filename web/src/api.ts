// Thin fetch wrapper + shared types. The API key (if the server has one) is kept in
// localStorage and sent as a header; where a header is impossible (img/video/ws) a
// short-lived read-only media token goes into the URL instead (see withKey).

export const keyStore = {
  get: () => localStorage.getItem("traffic-ai-key") ?? "",
  set: (k: string) => localStorage.setItem("traffic-ai-key", k),
};

export class ApiError extends Error {
  status: number;
  detail: unknown;
  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
    this.status = status;
    this.detail = detail;
  }
}

export async function api<T = any>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers: Record<string, string> = { "x-api-key": keyStore.get(), ...(init.headers as any) };
  let body = init.body;
  if (init.json !== undefined) {
    headers["content-type"] = "application/json";
    body = JSON.stringify(init.json);
  }
  const r = await fetch(path, { ...init, headers, body });
  if (!r.ok) {
    let detail: unknown = r.statusText;
    try {
      detail = (await r.json()).detail ?? detail;
    } catch {
      /* not json */
    }
    throw new ApiError(r.status, detail);
  }
  const ct = r.headers.get("content-type") ?? "";
  return (ct.includes("json") ? r.json() : r.text()) as Promise<T>;
}

/** Binary file (the browser inflates Content-Encoding: gzip by itself). */
export async function apiBytes(path: string): Promise<ArrayBuffer> {
  const r = await fetch(path, { headers: { "x-api-key": keyStore.get() } });
  if (!r.ok) throw new ApiError(r.status, r.statusText);
  return r.arrayBuffer();
}

// Short-lived, read-only media token for URLs that cannot send a header (img, video, ws,
// download links). The API key itself never goes into a URL once a token is available.
let mediaToken: string | null = null;

export async function refreshMediaToken(): Promise<void> {
  try {
    const r = await api<{ token: string | null }>("/api/media-token", { method: "POST" });
    mediaToken = r.token;
  } catch {
    mediaToken = null;            // older server: fall back to ?key=
  }
}

export const withKey = (path: string) => {
  const sep = path.includes("?") ? "&" : "?";
  if (mediaToken) return `${path}${sep}token=${encodeURIComponent(mediaToken)}`;
  const k = keyStore.get();
  return k ? `${path}${sep}key=${encodeURIComponent(k)}` : path;
};

export function wsUrl(path: string) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return withKey(`${proto}://${location.host}${path}`);
}

export function errorText(e: unknown): string {
  if (e instanceof ApiError && Array.isArray(e.detail))
    return (e.detail as any[]).map((d) => (d.loc ? `${d.loc}: ${d.msg}` : JSON.stringify(d))).join("\n");
  if (e instanceof Error) return e.message;
  return String(e);
}

// ---- types
export type Pt = [number, number];

export interface LineCfg {
  id: string;
  points: [Pt, Pt];
  in_direction_label: string;
  out_direction_label: string;
  forbidden_direction: "in" | "out" | null;
  min_crossing_threshold: number;
  capacity_vph: number | null;
}

export type CongestionLevel = "LOW" | "MEDIUM" | "HIGH";

export type ZoneKind = "generic" | "arm" | "carriageway" | "crossing" | "stop_allowed";

export interface ZoneCfg {
  id: string;
  polygon: Pt[];
  kind: ZoneKind;          // the main kind (= kinds[0]; decides the colour)
  kinds?: ZoneKind[];      // every job of this zone, e.g. ["arm", "carriageway"]
  length_m: number | null;
  stop_line: string | null;
}

/** A hand-drawn lane: left and right edge, each clicked in the direction of travel. */
export interface LaneCfg {
  id: string;
  name: string;
  color: string;           // "" = next colour of the lane palette
  left: Pt[];
  right: Pt[];
  centre?: Pt[] | null;    // brush-drawn: the stroke and width, so the width can be changed later
  width_px?: number | null;
}

/** A zone's kinds; older configs only have `kind`. */
export const zoneKinds = (z: { kind: string; kinds?: string[] }): string[] =>
  z.kinds && z.kinds.length ? z.kinds : [z.kind];

export interface CalibrationCfg {
  image_points: Pt[] | null;
  world_size_m: [number, number] | null;
  world_points: Pt[] | null;
  gsd_m_per_px: number | null;
}

export interface CameraCfg {
  id: string;
  name: string;
  start_time: string | null;
  source: {
    type: string; uri: string; fps_override: number | null; start_s: number; end_s: number | null;
    autostart?: boolean; stream?: StreamCfg | null;
  };
  model: {
    weights: string; imgsz: number; device: number | string; quantize: number; conf_default: number;
    conf_per_class: Record<string, number>; class_map: Record<string, string>; classes: string[] | null;
    suppress_riders: boolean; rider_overlap: number;
  };
  tracker: {
    type: string; lost_track_seconds: number; activation_threshold: number; high_conf_threshold: number;
    min_iou: number; min_consecutive_frames: number;
  };
  lines: LineCfg[];
  zones: ZoneCfg[];
  lanes?: LaneCfg[];
  calibration: CalibrationCfg | null;
  speed: {
    window_s: number; min_track_s: number; ema: number; max_jump_m: number; limit_kmh: number; tolerance_kmh: number;
    auto: boolean; hfov_deg: number | null; ground_offset_m: number; max_range_m: number; min_elevation_deg: number;
    height_source: "auto" | "manual" | "reference" | "takeoff" | "height";
    takeoff_height_m?: number; height_m?: number | null;
    reference: { points: [Pt, Pt]; length_m: number; t: number } | null;
  };
  daynight: {
    enabled: boolean; roi: string | null; night_below: number; day_above: number; headlight_share: number;
    hold_s: number; sample_every_s: number;
    night: { conf_default: number; conf_per_class: Record<string, number> | null; lost_track_seconds: number; enhance: boolean };
  };
  analytics: {
    bin_s: number; pcu: Record<string, number>; count_classes: string[] | null; free_flow_kmh: number;
    queue_speed_kmh: number; los_vc_bounds: number[];
  };
  events: {
    enabled: boolean; stopped_speed_kmh: number; stopped_seconds: number; congestion_index: number;
    congestion_bins: number; health_no_frame_s: number; health_frozen_s: number; snapshot_dir: string;
    // area congestion (older saved cameras may not have these yet: the server fills the defaults)
    congestion_area?: boolean; congestion_low_s?: number; congestion_medium_s?: number; congestion_high_s?: number;
    congestion_min_level?: CongestionLevel; congestion_min_vehicles?: number; congestion_min_share?: number;
    congestion_speed_kmh?: number; congestion_grace_s?: number; congestion_lines_alert?: boolean;
    ped_auto?: boolean; ped_auto_s?: number;
  };
  output: { dir: string; live_publish_hz: number };
}

export interface StreamCfg {
  mode: "pull" | "push"; url: string | null; protocol: string | null; transport: "tcp" | "udp";
  transcode: "auto" | "copy" | "x264" | "nvenc"; fps: number | null; segment_s: number; has_push_key?: boolean;
}

export interface PushUrls {
  rtmp: string; rtmp_server: string; rtmp_stream_key: string; rtsp: string; srt: string; whip: string; whip_token: string;
}

export interface StreamStatus {
  status: { state: string; since?: number; last_error?: string | null; reconnects?: number; session?: string | null; runs?: number };
  mode: "pull" | "push"; protocol: string | null; url: string | null; push?: PushUrls;
  ingest_job?: { state: string; restarts: number } | null;
}

export interface Session {
  session: string; created: number; ended: boolean; runs: number; fps: number; duration_s: number; recorded_s: number;
}

export interface TimeMap {
  session: string; fps: number; ended: boolean;
  runs: { run: string; play_start: number; offset_s: number; duration_s: number }[];
}

export const isLive = (cfg?: { source: { type: string } } | null) => cfg?.source.type === "stream";

export interface VideoMeta {
  width: number; height: number; fps: number; vfr: boolean; duration_s: number; frames: number;
  codec?: string; size_bytes?: number; original?: string; vfr_converted?: boolean; dji_telemetry?: boolean;
}

export interface Progress {
  state: string; frames: number; total: number | null; video_ts: number; fps: number;
  elapsed_s: number; eta_s: number | null; totals?: Record<string, { in: number; out: number }>;
}

export interface CameraRow {
  id: string; name: string; source_uri: string; status: string; meta: VideoMeta | Record<string, never>;
  last_run: any; updated_at: string; created_at: string; progress?: Progress | null;
  config?: CameraCfg; job?: any;
}

export interface Meta {
  canonical_classes: string[];
  zone_kinds: string[];
  tracker_types: string[];
  weights: string[];
  default_weights: string;
  analytics_defaults: CameraCfg["analytics"];
}

export const fmtTime = (iso: string | null | undefined) =>
  iso ? new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "medium" }) : "–";
export const fmtClock = (iso: string) =>
  new Date(iso).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit" });
export const fmtNum = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(d);
export const fmtDur = (s: number | null | undefined) => {
  if (s === null || s === undefined) return "–";
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return m ? `${m}m ${r}s` : `${r}s`;
};
export const fmtBytes = (b?: number) =>
  !b ? "–" : b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${(b / 1e6).toFixed(0)} MB`;
