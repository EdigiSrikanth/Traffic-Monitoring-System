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

The API key lives in `.env` as `API_KEY`. The dashboard asks for it once per browser. If you
clear `API_KEY`, auth is turned off, so only do that on a trusted network.

## Situations

| Situation | Action |
| --- | --- |
| Add a video | In Videos, upload it or add it from the server library. In Setup, draw lines and zones, calibrate and check the bird's-eye view, then Save & process. Before trusting the counts, compare them with a manual count on 15 minutes of footage. |
| Status stuck at "Processing" after an API restart | Runs don't survive an API restart. On restart the status is set to "Interrupted"; press Process again. |
| A run failed | On the Run page, open "Show processing log", or read `out/logs/<id>_process.log`. Common causes are CUDA out of memory (lower `MAX_PARALLEL_JOBS` or imgsz), an unreadable video, or a TensorRT engine built for a different input size. |
| Counts look too high or low | Replay the video on the Run page (step frame by frame with , and .; click a vehicle to see its track). Classify each error as a missed detection, an ID switch on the line, a double count or a class confusion. The fixes, in that order: per-class confidence, "keep lost track" seconds, moving the line, more training data. |
| Speeds 10–20 % off | The calibration rectangle size or the FPS is wrong. Re-measure the rectangle. Variable-frame-rate uploads are converted automatically; check that the video's metadata shows "converted to constant frame rate". |
| Night counts drop | Check the day/night events. Lower the night confidence in Setup, or enable CLAHE enhancement (test both ways). |
| New model version | Run `./run.sh -m eval.run_all` before and after. Switch `DEFAULT_WEIGHTS` or the camera's model only if no metric regresses. Keep the old weights for rollback. |
| TensorRT engine fails to load | It was built on another GPU or TensorRT version, or for a different imgsz. Rebuild with `./run.sh -m tools.export_engine --imgsz 960 --batch 1 --static`. |
| Disk filling up | Overlay data is in `out/<id>/overlay/` (about 400 KB per minute of video) and snapshots in `media/snapshots/`. Old burned-in `annotated*.mp4` files from before 2026-11-18 can be deleted. Deleting a video in the dashboard removes both, plus its DB rows. Raw crossings and vehicles have 90-day retention. |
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
