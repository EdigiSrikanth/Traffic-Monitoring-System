# Operations runbook

Run all commands from `/opt/ai-projects/37-Drone-Video-Analysis/traffic-ai`.

## Start and stop

| Task | Command |
| --- | --- |
| Start everything | `./start.sh` (starts TimescaleDB and Redis, then the API and dashboard on port 8610) |
| Run in the background | `nohup ./start.sh > out/api.log 2>&1 &` |
| Stop the API | `pkill -f "uvicorn api.main:app"`. Running jobs get SIGTERM and flush what they have. |
| Stop the data services | `docker compose stop timescaledb redis` (data stays in the `dbdata` volume) |
| Health | `curl localhost:8610/health` returns `{"ok":true,"db":true,...}` |
| Metrics | `curl localhost:8610/metrics` (Prometheus text format) |
| Monitoring stack | `docker compose --profile monitoring up -d`: Prometheus on 127.0.0.1:19090, Grafana on 127.0.0.1:13000 |

The API key lives in `.env` as `API_KEY`. The dashboard asks for it once per browser and
sends it as a header; URLs (video, images, WebSocket) carry a signed read-only media token
instead, and access logs redact both. If you clear `API_KEY`, auth is turned off:
`start.sh` then refuses to listen on all interfaces unless `HOST=127.0.0.1` or
`ALLOW_NO_AUTH=1`. Rotating `API_KEY` also revokes every media token.

## Situations

| Situation | Action |
| --- | --- |
| Add a video | In Videos, upload it or add it from the server library. In Setup, draw lines and zones, calibrate and check the bird's-eye view, then Save & process. Before trusting the counts, compare them with a manual count on 15 minutes of footage. |
| Status stuck at "Processing" after an API restart | File runs don't survive an API restart. On restart the status is set to "Interrupted"; press Process again. Live cameras with `source.autostart: true` start again by themselves. |
| Status "Restarting" | A live worker exited or hung (no heartbeat for 60 s) and is started again after 1, 2, 4 … 60 s. After 5 restarts in 10 minutes it is marked Failed; the log shows each restart. Restarts never delete the camera's data. |
| Add a live camera | Videos → Add a live stream. Pull: paste the URL and press Test connection first; it names the problem (refused, timeout, no video track, protocol not allowed). Push: create it, then enter the RTMP URL in DJI Pilot / Fly (Custom RTMP) or OBS. |
| Push camera never goes live | `./run.sh -m services.mediamtx status` must show it running (start.sh starts it). A refused key shows in `out/logs/api.log` as "MediaMTX publish … refused: wrong key" (press New key and update the device). Open ports 11935/tcp (RTMP), 18554/tcp (RTSP), 18890/udp (SRT) in the firewall only for the protocols you use. |
| Live stream "No video (retrying)" | The Stream card shows FFmpeg's last error. The ingest retries every 1–5 s forever. Its log is `out/logs/<id>_ingest.log`. A DJI stream with a black or broken picture should use Recording = Normalise (the default). |
| Live video far behind | The LIVE chip shows how far the AI is behind. Above a few seconds the GPU is not keeping up: reduce imgsz or the number of live cameras. Lag-based frame skipping is Phase 3. |
| Disk filling with recordings | Live recordings are in `media/live/<id>/<session>/` (about 1 GB per hour at 1080p). There is no automatic retention yet (Phase 4); delete old session folders, or delete the camera. Recording pauses by itself above `DISK_CRITICAL_PCT`. |
| `stream_down` / `stream_gap` events | The live source delivered no frames for `events.health_no_frame_s`, or its clock broke (reconnect, encoder restart). Vehicles in view were recorded up to the break, then tracking restarted; nothing is counted or measured across the gap. |
| `data_loss` event | Rows could not reach the DB: the queue was full, or the DB was down AND the fallback file (`out/<id>/db_fallback*.jsonl`, capped at 512 MB) was full. Rows that reached the fallback are replayed automatically when the DB is back. |
| A run failed | On the Run page, open "Show processing log", or read `out/logs/<id>_process.log`. Common causes are CUDA out of memory (lower `MAX_PARALLEL_JOBS` or imgsz), an unreadable video, or a TensorRT engine built for a different input size. |
| Counts look too high or low | Replay the video on the Run page (step frame by frame with , and .; click a vehicle to see its track). Classify each error as a missed detection, an ID switch on the line, a double count or a class confusion. The fixes, in that order: per-class confidence, "keep lost track" seconds, moving the line, more training data. |
| Speeds 10–20 % off | The calibration rectangle size or the FPS is wrong. Re-measure the rectangle. Variable-frame-rate uploads are converted automatically; check that the video's metadata shows "converted to constant frame rate". |
| Night counts drop | Check the day/night events. Lower the night confidence in Setup, or enable CLAHE enhancement (test both ways). |
| New model version | Run `./run.sh -m eval.run_all` before and after. Switch `DEFAULT_WEIGHTS` or the camera's model only if no metric regresses. Keep the old weights for rollback. |
| TensorRT engine fails to load | It was built on another GPU or TensorRT version, or for a different imgsz. Rebuild with `./run.sh -m tools.export_engine --imgsz 960 --batch 1 --static`. |
| Congestion clip says "still being prepared" | Clips are written in the background 2–5 s after the event (CPU encode, no GPU). If it never appears, the worker log (`out/logs/<id>_process.log`) has an "evidence clip … failed" line. Direct live reads (`source.type: rtsp`) have no recording, so congestion there gets the photo only. |
| Disk filling up | Overlay data is in `out/<id>/overlay/` (about 400 KB per minute of video) and snapshots and congestion clips (about 5 MB each) in `media/snapshots/`. Old burned-in `annotated*.mp4` files from before 2026-11-18 can be deleted. Deleting a video in the dashboard removes both, plus its DB rows. Raw crossings and vehicles have 90-day retention (by the rows' own timestamps). Optional, off by default: `RETENTION_EVENTS_DAYS`, `RETENTION_BINS_DAYS`, `SNAPSHOT_RETENTION_DAYS` in `.env`. Above `DISK_CRITICAL_PCT` (95 %) new runs are refused; `/health` shows `disk_pct`. Worker logs rotate at 20 MB. |
| Backups | Nightly: `docker compose exec -T timescaledb pg_dump -U postgres -Fc traffic > backup_$(date +%F).dump`. Configs are in the `cameras` table. |
| Restore | `docker compose exec -T timescaledb pg_restore -U postgres -d traffic --clean < backup.dump` |

## Accuracy checks (spec section 18)

| What | Tool | Target |
| --- | --- | --- |
| Line counts | `./run.sh -m eval.count_eval out/<id>/crossings.csv gt_counts.csv` | ≤ 3 % total, ≤ 5 % per major class |
| Tracking | `./run.sh -m eval.mot_metrics gt_mot.txt pred_mot.txt` (predictions come from `services.worker --mot`) | IDF1 ≥ 0.75 |
| Speed | `./run.sh -m eval.speed_validation out/<id>/vehicles.csv gps_passes.csv` | MAPE < 5 % |
| All clips | `./run.sh -m eval.run_all eval/clips.yaml` writes `eval/reports/<time>.md` | No regressions |
| Throughput | `./run.sh -m tools.benchmark <config>` | At or above source FPS |
