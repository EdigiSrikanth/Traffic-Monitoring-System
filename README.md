# traffic-ai

Traffic monitoring from video: tracked vehicles, directional line counts, km/h speeds,
day/night switching, flow analytics (PCU, LOS, density, queue, OD) and events, stored in
TimescaleDB with live state on Redis. Built on the fine-tuned YOLO26x detector,
`supervision`, and Roboflow `trackers` (ByteTrack).

The design follows *Traffic Monitoring System — Project Documentation & End-to-End
Implementation Guide*, a copy of which is in `../Traffic-Monitoring-Rnd/`.

What's implemented, by phase:
- **Phases 0–3:** the processing pipeline and storage.
- **Phase 4:** the FastAPI backend and React dashboard.
- **Phase 5:** the job runner for uploaded files.
- **Live streams (live plan, Phases 0–2):** pull (RTSP, RTMP, HTTP-FLV, HLS, SRT, UDP) and push
  (RTMP/RTSP/SRT/WHIP into our own MediaMTX), recorded and analysed with frame-exact overlays.
- **Phase 6:** the evaluation suite, metrics, Docker files and runbook (`docs/RUNBOOK.md`).

## Dashboard (quick start)

```bash
cd /opt/ai-projects/37-Drone-Video-Analysis/traffic-ai
./start.sh                       # DB + Redis + API + dashboard
# open http://<this-machine>:8610 and enter API_KEY from .env
```

| Page | What you do there |
| --- | --- |
| **Videos** | Upload a video (drag and drop) or pick one already on the server (`samples/`). Shows status and progress for each video. Variable-frame-rate uploads are converted to constant frame rate automatically. |
| **Setup** | Draw count lines (the green arrow marks the "in" side; Flip swaps it) and zones (arm, carriageway, crossing, stop-allowed). Calibrate speed with four road points or metres per pixel, then check the bird's-eye view. Choose the processing segment with the frame slider, and set thresholds, speed limit, day/night, PCU and LOS bands. |
| **Run** | Start or stop processing. The player shows the original video with boxes, speeds, trails, lines, zones and the info card drawn on top by the browser. Results appear 10 seconds at a time while the job runs. You can toggle each layer, filter by class or "over limit only", click a vehicle to see its speed curve and crossings, jump to events from markers on the seek bar, step frame by frame, and play at 0.25×–4×. Also shows progress and ETA, live line counts, an event feed, the run summary and the processing log. |
| **Analytics** | Headline numbers (vehicles, average and 85th-percentile speed, peak flow and PCU/h, open events); volume over time stacked by class; vehicles by class; speed histogram with the p85 and speed-limit lines; a line-metrics table (flow, PCU/h, space-mean speed, headway, v/c, LOS, congestion index); speed and flow per line; zone occupancy, density and queue; turning-movement matrix; the vehicle list; CSV exports. |
| **Events** | Overspeed, wrong-way, stopped vehicle, congestion, pedestrian on the road, camera health, day/night and live-stream events. Vehicle events carry a photo of the vehicle. **Congestion** carries a full-frame photo of the road and a 10 s video clip before the event (▶ Clip), with the AI boxes drawn (`events.congestion_clip_s`, CPU only, written a few seconds after the event). Filter them and acknowledge them. |

Each video is processed in its own worker process (`MAX_PARALLEL_JOBS`, default 1, run at
once; the rest queue). A crash only fails that run. For frontend development, run
`cd web && npm run dev` (port 5173, proxied to the API).

## Setup

The code uses the shared venv `/opt/ai-projects/37-Drone-Video-Analysis/venv` (torch,
ultralytics 8.4.102, opencv) without modifying it. The extra packages live in `./.pydeps`,
and `run.sh` puts both on the path.

```bash
cd /opt/ai-projects/37-Drone-Video-Analysis/traffic-ai
../venv/bin/pip install --no-deps --target .pydeps -r requirements.txt   # once
./run.sh -m pytest -q                                                    # unit + integration tests (~1 min)
cd web && npm install && npm run build && cd ..                          # dashboard (served by the API)
cp .env.example .env    # set DB_PASSWORD (a generated .env already exists on this box)
docker compose up -d timescaledb redis                                   # 127.0.0.1:5442 / :6392
```

`weights/yolo26x_traffic.pt` is a symlink to
`/opt/ai-projects/9-Yolo-FineTuning/2-apr/runs/detect/06-runs1/final1/yolo26x/weights/best.pt`.

Detector classes are mapped once to canonical names in the camera YAML (`model.class_map`):

| Model class | Canonical name |
| --- | --- |
| two-wheeler | motorcycle |
| tricycle, awning-tricycle | auto_rickshaw |
| van | lcv |

## Command line (no dashboard)

```bash
# CSV + overlay data into out/<camera_id>/
./run.sh -m services.worker configs/cameras/drone_roundabout_demo.yaml

# also TimescaleDB + Redis (live:<cam> pub/sub at 2 Hz: numbers only, no pixels)
./run.sh -m services.worker configs/cameras/drone_roundabout_demo.yaml --sink both

# options: --burn-in (QA MP4, CPU encode)  --start 66 --end 82  --max-frames N  --weights weights/best_960_b1_static.engine
```

Outputs in `out/<camera_id>/`:

| File | Contents |
| --- | --- |
| `overlay/` | What the dashboard draws: boxes, speeds and flags per frame in 10 s gzip chunks, plus `index.json` and `timeline.json` (crossings, events, vehicles) |
| `annotated.mp4` | Only with `--burn-in`: overlay burned into the video for offline QA |
| `crossings.csv` | One row per line crossing |
| `vehicles.csv` | One row per finished track: median and p95 speed, origin and destination zone |
| `flow_1m.csv` | Per line, direction and class: volume, PCU, time-mean and space-mean speed, p85 |
| `line_1m.csv` | Per line and direction: flow, PCU/h, headway, v/c, LOS, congestion index |
| `zone_1m.csv` | Occupancy, density, queue length |
| `events.csv` | Events, with snapshot paths in the payload |
| `summary.json` | Totals, OD matrix, per-stage latency |

Snapshots are saved to `media/snapshots/<camera_id>/`.

## Adding a camera

1. Copy `configs/cameras/example_cctv.yaml`.
2. Grab a frame: `ffmpeg -ss 10 -i clip.mp4 -frames:v 1 frame.jpg`.
3. Calibrate. Click the four corners interactively with
   `./run.sh -m tools.calibrate frame.jpg --width W --length L`, or pass them headless with
   `--points x,y x,y x,y x,y`. Check the `frame_birdseye.jpg` it writes: lane markings
   should come out straight and parallel.
4. Draw lines (two points each). The "in" side is shown by the green arrow on the overlay.
   Zones are polygons with one or more kinds (`kinds: [arm, carriageway]`, or the older
   single `kind: arm`); in Setup, tick the boxes under "Used for":
   - `arm`: a junction approach, used for the OD matrix
   - `carriageway`: pedestrians here raise events
   - `crossing`: a pedestrian crossing
   - `stop_allowed`: signals or parking, where stopped-vehicle events are suppressed
   - none ticked (`generic`): occupancy only (every zone measures occupancy anyway)

   So one polygon can be a junction arm AND a carriageway. The one combination refused is
   `carriageway` + `crossing`: pedestrians alert "in a carriageway and not in a crossing", so
   such a zone would never alert. Draw the zebra crossing as its own small zone.
5. If the clip is variable-frame-rate (the worker logs a warning), re-encode it first:
   `ffmpeg -i in.mp4 -vsync cfr -r 25 out.mp4`.

## Tools

| Command | Purpose |
| --- | --- |
| `./run.sh -m tools.export_engine --imgsz 960 --batch 1 --static` | TensorRT FP16 engine in `weights/` |
| `./run.sh -m tools.benchmark <cfg> --weights A B --imgsz 960 1280` | Per-stage p50/p95, end-to-end FPS |
| `./run.sh -m tools.calibrate frame.jpg ...` | Homography, bird's-eye and 5 m grid check images |
| `./run.sh -m eval.speed_validation out/<cam>/vehicles.csv passes.csv` | MAPE against GPS passes (accept below 5%) |
| `./run.sh -m eval.count_eval out/<cam>/crossings.csv gt_counts.csv` | Count error against a manual count |
| `./run.sh -m eval.mot_metrics gt.txt pred.txt` | MOTA, IDF1 and ID switches (predictions come from `services.worker --mot pred.txt`) |
| `./run.sh -m eval.run_all` | Regression report over `eval/clips.yaml`, written to `eval/reports/<time>.md` |

## Measured on this box (RTX 5090, shared with a vLLM process)

**Since the AI/display split (2026-11-18), on full clips:** the worker no longer draws or encodes.

| Clip | Before (FPS) | After (FPS) | Counts, speeds, events |
| --- | --- | --- | --- |
| DJI_20260715172627_0007, 1924 frames | 27.8 | 85.6 | identical |
| Roundabout night, 479 frames | 21.0 | 64.2 | identical |

Earlier benchmark, demo clip, pipeline including drawing, 300 frames, 1080p at 29.97 FPS:

| Weights | imgsz | End-to-end FPS | Detect p50 / p95 (ms) |
| --- | --- | --- | --- |
| `.pt` | 960 | 70.9 | 6.2 / 23.9 |
| `.pt` | 1280 | 37.9 | 24.9 / 30.5 |
| `.engine` (static, batch 1) | 960 | 68.8 | 5.5 / 21.7 |

## Known issues and differences from the spec

- **ByteTrack location.** `sv.ByteTrack` is gone from supervision 0.31. ByteTrack now comes
  from the `trackers` package (`ByteTrackTracker`), and `core/tracker.py` wraps it. BoT-SORT
  through boxmot (AGPL) is optional (`tracker.type: botsort`).
- **Dynamic TensorRT engines fail to build** on TensorRT 11.1 ("no tactics" on a conv
  layer). Static engines work. Multi-camera batching (Phase 5) will need either a static
  batch-N engine or a newer TensorRT.
- **Engine speed-up is small here.** Detect p95 is dominated by CPU pre-processing and
  sharing the GPU. Profile again on a dedicated GPU.
- **Riders.** The VisDrone-style model labels motorcycle riders as `person`.
  `model.suppress_riders` (on by default) drops person boxes that sit mostly inside a
  two-wheeler or bicycle box.
- **DJI clocks.** The MP4 `creation_time` in DJI files did not match the file name. Set
  `start_time` in the YAML when wall-clock bins matter.
- **Moving drones.** The demo drone drifts, so pixel lines and zones only hold for short
  hovers, and its speed uses a rough GSD. Stabilisation and telemetry-based GSD are Phase 5b.
- **Placeholder values.** PCU factors, LOS v/c bands and capacities are placeholders until
  real IRC values are supplied.
- **Port conflicts.** Ports 5433, 6380 and the MediaMTX defaults were already taken on this
  box, so compose uses 5442, 6392 and (profile `live`) 18554/18888/18889.
- **Untested Docker image.** `docker/app.Dockerfile` and the `app`/`monitoring` compose
  profiles validate (`docker compose config`), but the GPU app image has not been built here.
  The tested way to run the system is natively, with `./start.sh`.
- **Live streams (Phases 1–2).** See [Live streams](#live-streams). Not built yet: an
  annotated download of a live recording, retention for recordings, multi-camera GPU
  batching and lag-based frame skipping (Phases 3–5).
- **Restart recovery.** File runs don't survive an API restart: on start-up they are marked
  "Interrupted". Live cameras with `source.autostart: true` are started again, keeping their
  data. A live worker that crashes, or hangs (no heartbeat for 60 s), is restarted with
  backoff, at most 5 times in 10 minutes.
- **Existing 90-day retention drops old-dated videos.** The `crossings`/`vehicles` retention
  in `001_init.sql` drops rows by their timestamp, and recorded videos carry their recording
  date: rows of a clip filmed more than 90 days ago can be dropped right after processing.
  New retention for events and bins (`services/retention.py`) is off unless set in `.env`.
- **Media URLs carry a token, not the key.** `<video>`, `<img>` and the WebSocket use a signed,
  read-only token from `POST /api/media-token` (8 h). `?key=` still works while
  `ALLOW_KEY_IN_URL=1` (default) and can be switched off once every browser has reloaded.

## Live streams

Videos → **Add a live stream**:

- **Camera URL (pull):** paste any of `rtsp://`, `rtsps://`, `rtmp://`, `rtmps://`, `http(s)://…/x.flv`,
  `http(s)://…/index.m3u8`, `srt://`, `udp://`. **Test connection** shows the protocol, codec, size and
  frame rate, or why the stream cannot be opened. The password is stored encrypted and never shown again.
- **Drone / encoder sends to us (push):** you get publish addresses with a private key, for example
  `rtmp://<host>:11935/cam_<id>?user=cam&pass=<key>` for DJI Pilot / Fly "Custom RTMP", plus a server
  and stream key for OBS, RTSP, SRT and WHIP. A wrong key is refused, only one publisher per camera,
  and the key can be rotated.

Then **Setup** (draw lines on the live frame) and **Go live**. The Run page plays the stream with the
AI overlay, about 4–8 s behind real time, and pauses at the newest analysed frame rather than showing
video without boxes. Counts, events and the stream state update live. Every Start…Stop is a
**recording session** that you can replay later.

```
pull URL ─────────────────────────────┐
push ─► our MediaMTX (:11935/:18554) ─┴─► ingest (FFmpeg, one per camera) ──► media/live/<cam>/<session>/run_NNN/*.ts
                                            normalise: fixed fps, keyframe     ├─► AI worker (SegmentSource)
                                            every 2 s, strips DJI SEI          └─► browser (hls.js + timemap)
```

| Part | Does |
|---|---|
| `core/streams.py` | URL rules, per-protocol FFmpeg options (`-reconnect` only for http, RTSP over TCP), probe, ingest command |
| `services/ingest.py` | One supervised FFmpeg per camera, writing 2 s HLS segments. Reconnects with backoff, stall watchdog, disk guard. Each reconnect is a new *run* in the same session |
| `core/source.py` `SegmentSource` | The worker reads the same segments. Session time = run offset + PTS. Each new run is a discontinuity (tracking/speed reset, `stream_gap` event). Resumes after a worker restart |
| `services/mediamtx.py` | Our own MediaMTX (separate from the one on :1935/:8554). Every publish/read goes through `/internal/mediamtx-auth` |
| `OverlayPlayer.tsx` | Plays the session playlist. UI in session time, converted with `/live/<session>/timemap` |

**Frame-exactness:** a test stream that encodes the frame number in its pixels was recorded with an
outage in the middle. Headless Chrome then compared the frame it showed with the frame the worker
analysed: 133/133 frames matched after seeking, across both runs.

Lessons taken from `Live-Drone-Analytics/optimisation/app_v3_opt.py` (and its review):

- `-reconnect*` is passed only to http(s) inputs. On RTMP/RTSP inputs it makes FFmpeg exit with code 8.
- DJI feeds are re-encoded by default, because they carry SEI type 245, broken DTS and frame rates like 1000/1.
- `+igndts` is never used.
- Readiness is detected from real segments, not a fixed `sleep(8)`.
- Reconnects are automatic. The reference had none.

Speed on streams: no DJI telemetry arrives over a stream, so speeds use manual calibration or the
car-size scale (about ±25 %). Setup and the Run page say so.

## How speed is measured

Speed is on by default. Setup → Speed calibration offers four modes:

| Mode | When to use | Accuracy |
| --- | --- | --- |
| **Automatic** (default) | DJI videos: per-frame telemetry, the camera's **measured** focal length and lens distortion, and the height above the road measured by motion parallax whenever the drone moves (otherwise barometric, flagged as such). Every pixel is ray-cast onto flat ground. Without telemetry, the scale is approximated from car sizes. | Telemetry: see `docs/SPEED_RD.md`. Hover clips use barometric height, cross-checked to about ±5 %; for an exact value use "From a known distance". Car size: rough (about ±25 %). |
| Road rectangle | Fixed cameras. Click 4 road points and enter the measured size. | Best, typically 3–5 % after validation |
| Metres per pixel | Straight-down drone, fixed altitude | Good if the value is right |
| Off | No speeds | – |

Setup also has **Measure distance** (a ruler on the road) and **Height above the road →
From a known distance**, which fixes the height from one length you have measured.

The processed video shows `class NN km/h` on every vehicle, with red boxes over the speed
limit (+ tolerance). The panel names the speed source and gives the average of moving
vehicles. Validate with a GPS-logged test drive (`eval.speed_validation`) before using speeds
for enforcement.

### Who does what: GPU for AI, browser for display

| Part | Runs on | Does |
| --- | --- | --- |
| Worker (`services/worker.py`) | GPU (YOLO) + CPU (decode, tracking, analytics) | Detects, tracks, measures speed, counts and writes events. It writes numbers only: `out/<id>/overlay/` (`services/overlay.py`), CSV/DB rows, and the Redis live state |
| API (`api/main.py`) | CPU, I/O only | Serves the original video and the overlay files. It never renders or re-encodes video |
| Browser (`web/src/overlay/`, `components/OverlayPlayer.tsx`) | The viewer's machine | Plays the original video and draws every overlay on a canvas, synced to the exact frame (`requestVideoFrameCallback`; frame = round(time × fps), checked against the decoded pixels). Builds downloads |

Decoding stays on the CPU on purpose. OpenCV decodes a 1080p H.264 frame in 1.45 ms, while
the NVDEC pipe took 1.95 ms because of the copy back from the GPU, and it converts colours
slightly differently, which would change detections.

### Playback and download speeds

The speed buttons (0.25×–4×) set the player's playback rate; no re-encode is needed.
**Download N×** builds the MP4 in your browser (WebCodecs H.264 + mp4-muxer). It contains the
original frames with the layers you have switched on, re-timed to the selected speed: slow
motion shows each frame longer, fast forward skips frames at the same frame rate. For
example, 0.5× of a 64.2 s clip gives 128.4 s, with all 1924 frames. It needs Chrome, Edge,
Safari 16.4+ or Firefox 130+. Headless Chrome took about 2 minutes for that clip with
software encoding; a desktop browser with hardware encoding is faster.
