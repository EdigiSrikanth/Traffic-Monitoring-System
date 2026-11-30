// Annotated-video export made in the viewer's browser (WebCodecs + mp4-muxer): the original
// video frame + the same canvas overlay the player shows, re-timed to the chosen speed.
// Nothing is rendered or encoded on the server, so its GPU stays free for AI.
import { ArrayBufferTarget, Muxer } from "mp4-muxer";
import { drawOverlay, Layers } from "./draw";
import { OverlayStore } from "./loader";

export const canExport = () => typeof window !== "undefined" && "VideoEncoder" in window && "VideoFrame" in window;

export interface ExportOpts {
  src: string; store: OverlayStore; layers: Layers; speed: number; title?: string;
  from: number; to: number;                          // video time range (s)
  onProgress: (frac: number) => void; signal: AbortSignal;
}

async function pickCodec(w: number, h: number, fps: number) {
  for (const codec of ["avc1.640033", "avc1.640028", "avc1.4d0033", "avc1.4d0028", "avc1.42e033"]) {
    const cfg: VideoEncoderConfig = { codec, width: w, height: h, bitrate: Math.round(w * h * fps * 0.12),
      framerate: fps, latencyMode: "quality", avc: { format: "avc" } };
    try {
      if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg;
    } catch { /* try the next one */ }
  }
  throw new Error("This browser cannot encode H.264 video (try Chrome or Edge).");
}

function once(el: HTMLVideoElement, ev: string, signal: AbortSignal) {
  return new Promise<void>((res, rej) => {
    const abort = () => { cleanup(); rej(new DOMException("Export cancelled", "AbortError")); };
    const fail = () => { cleanup(); rej(new Error("The video could not be decoded for export.")); };
    const done = () => { cleanup(); res(); };
    const cleanup = () => {
      el.removeEventListener(ev, done);
      el.removeEventListener("error", fail);
      signal.removeEventListener("abort", abort);
    };
    el.addEventListener(ev, done);
    el.addEventListener("error", fail);
    signal.addEventListener("abort", abort);
  });
}

export async function exportVideo(o: ExportOpts): Promise<Blob> {
  if (!canExport()) throw new Error("This browser has no WebCodecs video encoder (use a recent Chrome, Edge or Safari).");
  const { store, speed, signal } = o;
  const fps = store.idx.fps;
  const W = store.idx.width - (store.idx.width % 2), H = store.idx.height - (store.idx.height % 2);

  const v = document.createElement("video");
  v.muted = true;
  v.preload = "auto";
  v.src = o.src;
  await once(v, "loadeddata", signal);

  // which source frames, and when each is shown in the output
  const f0 = Math.round(o.from * fps), f1 = Math.round(o.to * fps);
  const plan: { k: number; ts: number; dur: number }[] = [];
  let outFps: number;
  if (speed < 1) {                              // slow motion: every frame, shown longer
    outFps = fps * speed;
    for (let k = f0; k < f1; k++) plan.push({ k, ts: ((k - f0) / outFps) * 1e6, dur: 1e6 / outFps });
  } else {                                      // fast: keep the frame rate, skip frames
    outFps = fps;
    for (let j = 0; ; j++) {
      const k = f0 + Math.round(j * speed);
      if (k >= f1) break;
      plan.push({ k, ts: (j / fps) * 1e6, dur: 1e6 / fps });
    }
  }
  if (!plan.length) throw new Error("Nothing to export in this range.");

  if (o.layers.heat && store.heat) await store.heat.loadAll();     // the map from the first frame
  const cfg = await pickCodec(W, H, outFps);
  const target = new ArrayBufferTarget();
  // no frameRate: mp4-muxer wants an integer; exact timing comes from each frame's timestamp
  const muxer = new Muxer({ target, video: { codec: "avc", width: W, height: H },
    fastStart: "in-memory", firstTimestampBehavior: "offset" });
  let encErr: unknown = null;
  const enc = new VideoEncoder({ output: (c, m) => muxer.addVideoChunk(c, m), error: (e) => (encErr = e) });
  enc.configure(cfg);

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d", { alpha: false })!;
  const gop = Math.max(1, Math.round(outFps * 2));

  try {
    for (let j = 0; j < plan.length; j++) {
      if (signal.aborted) throw new DOMException("Export cancelled", "AbortError");
      if (encErr) throw encErr;
      const { k, ts, dur } = plan[j];
      await Promise.all([store.load(store.chunkOf(k)), store.load(store.chunkOf(k) - 1)]);
      const seeked = once(v, "seeked", signal);
      v.currentTime = (k + 0.3) / fps;             // inside frame k's display interval
      await seeked;
      ctx.drawImage(v, 0, 0, W, H);
      drawOverlay({ ctx, store, frame: k, t: k / fps, u: W / 1100, layers: o.layers, title: o.title });
      const vf = new VideoFrame(canvas, { timestamp: Math.round(ts), duration: Math.round(dur) });
      enc.encode(vf, { keyFrame: j % gop === 0 });
      vf.close();
      while (enc.encodeQueueSize > 6) await new Promise((r) => setTimeout(r, 2));
      if (j % 5 === 0) o.onProgress(j / plan.length);
    }
    await enc.flush();
    if (encErr) throw encErr;
    muxer.finalize();
    o.onProgress(1);
    return new Blob([target.buffer], { type: "video/mp4" });
  } finally {
    if (enc.state !== "closed") enc.close();
    v.removeAttribute("src");
    v.load();
  }
}
