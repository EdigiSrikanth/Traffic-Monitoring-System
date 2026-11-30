# Demo view: the presentation layout (hexagon heatmap, flow arrows, status bar)

> **Update (2026-11-27): "Demo view" is now the "Present" switch** in the player's play bar. It adds
> the status bar to whichever view is shown (Traffic / Flow / Density) and hides the info card.
> See `docs/AUDIT_2026-11-27.md`.

> **Update (2026-11-26): the hexagons moved to the Flight map.** They covered the detections,
> zones, lines and counts, so they are no longer drawn over the video. Demo view now keeps the
> detections, zones, lines and counts, and adds the status bar and the flow arrows. The hexagon
> heatmap is a layer of the **Flight map** (Run page → Map, and the Flight map page), lying on
> the street map.

*Built 2026-11-26.* Press **Demo view** under the player. It is also included in downloads.

## What the viewer sees
- **Status bar (top):**
  - location (the camera's name) and date / time;
  - overall status: **Free flowing** (green), **Slow** (yellow, LOW jam) or **Congested** (red,
    MEDIUM or HIGH jam);
  - vehicles counted so far;
  - average speed right now.
- **Hexagon heatmap:**
  - a honeycomb of hexes **5 m across** (about one car length or one lane), laid out **on the
    ground** from the drone telemetry, so far hexes look smaller, as if lying on the road;
  - shown only where at least 3 moving vehicles drove (no hexes on buildings or footpaths);
  - colour by **Speed** (red < 10 km/h, yellow 10–30, green 30+) or **Density** (share of time
    occupied: green < 15 %, yellow 15–40 %, red 40 %+);
  - busier hexes are more solid; thin gaps and darker outlines give the honeycomb look;
  - hover a hex for "≈ 42 vehicles · 18 km/h · occupied 12 % of the time".
- **Flow arrows:**
  - one smooth white arrow per **main** traffic direction (at least 5 % of vehicles and at least
    10 vehicles);
  - wider for busier directions;
  - the count sits on the arrow ("58 vehicles"); minor and noisy directions are hidden.
- **Legend (bottom left):** hexagon swatches with the real thresholds.
- **Vehicle labels:** class · speed, unchanged. Boxes, trails, zones, count lines, congestion
  boxes and the info card are hidden; switching Demo view off restores them.

## How it is made (no AI re-run)
- **Hexes:** `core/hexgrid.py` builds them from the heatmap grid (`services/heatmap.py`).
  - The image → ground transform comes from the drone telemetry or the manual calibration.
  - For new runs the worker records it in `overlay/ground.json`; older runs use the camera
    config.
  - Without a ground scale, hexes are laid out in image pixels.
- **Arrows:** come from each direction's centre line in `sections.json`, simplified, smoothed
  and drawn as a tapered ribbon (`core/hexgrid.arrow_polygon`).
- **Both renderers** (browser and server download) only fill the polygons stored in `heat.json`
  and `sections.json`, so they look the same.
- **Settings** (camera config):
  - `heat.hex_m` (5), `heat.hex_min_vehicles` (3) and `heat.style` (`hex` | `smooth`);
  - `paths.min_share` (0.05).
  - The player also has **Heatmap: Hexagons | Smooth**.

## Cost
- About 0.5 s per clip to build. `heat.json` grows by 20–100 KB.
- About 1 ms per frame in the browser; about 10–15 ms per frame in a 4K server download.
- No GPU.

## Tips for a demo
- Use a hover clip with a clear view of the junction.
- Pick **Speed** for traffic flow and **Density** to show queues.
- On zoomed-in or low-altitude views where 5 m hexes look large, set `heat.hex_m` to 3; on wide
  views, 8–10.
