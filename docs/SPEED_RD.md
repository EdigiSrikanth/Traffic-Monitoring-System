# Vehicle speed from DJI drone video: R&D notes (2026-11-17)

**Problem:** speeds read too high. Two causes were found and measured from the footage itself;
the speed estimator was not one of them. Before the fix, distances were 11 % too large on every
video, and on the 07-14 flights the total error was about 40 %.

## 1. Camera focal length: was 11 % off on every video

The pixel-to-metre conversion needs the camera's focal length in pixels (f).

- **What was used:** f = 1222 px. That assumes DJI's "24 mm equivalent" applies to the diagonal
  of the 16:9 video frame.
- **How it was measured:** the drone holds position while the gimbal tilts by a known angle (from
  the telemetry). Static scene points then move by exactly K·R·K⁻¹, which doesn't depend on
  height. SIFT matches between frame pairs, with a robust least-squares fit for f, lens
  distortion k1 and telemetry time lag. Tool: `tools/drone_selfcal.py rotation`.

| Clip | Pairs | f (px) | k1 | Lag (s) | Reprojection error |
| --- | --- | --- | --- | --- | --- |
| DJI_20260714200321 (tilt 0° → -38°, then +70° → -90°) | 50 | 1355.8 | 0.027 | 0.00 | 1.12 px |
| DJI_20260714201006 (tilt -88° → 0°) | 20 | 1368.4 | 0.038 | 0.00 | 1.22 px |

- **Result:** f = 1362 px at 1920 wide (HFOV 70.3°). The old value made every distance, and so
  every speed, 11 % too large.
- **Why:** DJI quotes the focal length for the 4:3 photo frame, and the 16:9 video keeps the full
  sensor width. A rule built on that ("4:3 rule", f = 1331 px) is within 2.3 % of the measurement
  and is the fallback for drones not yet measured.
- **Stored in:** `core/telemetry.py` `CAMERA_DB`, for the DJI Matrice 4T, read from the MP4
  `encoder` tag.

## 2. Height above the road: barometric altitude is relative to the take-off point

- **The issue:** DJI's `rel_alt` is barometric height above the take-off point. When the road is
  higher or lower than that point, every distance scales by the same ratio.
- **How it was measured:** motion parallax. While the drone translates with a fixed camera pose,
  a static ground point satisfies `D_a + H·g_a = D_b + H·g_b`, where D is the GPS position and g
  is the pixel's ground offset per metre of height. That gives `H = -(ΔD·Δg)/|Δg|²` per matched
  feature, at any gimbal pitch.
- **Separating road from raised objects:** trees, roofs and vehicles are closer than the road and
  give a smaller H. The road is the upper cluster (90th percentile per pair). The measured
  distribution was one tight cluster, with no features near the barometric height.

| Flight | Clip, camera | Pairs | rel_alt | True height above road | Offset |
| --- | --- | --- | --- | --- | --- |
| 2026-07-14 | 201006, straight down | 40 | 53.0 m | 41.0 m | 12.0 m (IQR 11.7–12.3) |
| 2026-07-14 | 200321, 38° oblique | 40 | 52.9 m | 40.0 m | 12.9 m (IQR 12.3–13.8) |

- **Result:** on the 07-14 flights the road was about 12 m above the take-off point, which
  overstated distances by 27–30 %. Combined with the focal error, speeds read about 40 % high.
- **When it runs:** automatically when processing any clip that contains drone movement (results
  cached per video). It's only applied when it was measured within 300 m of the processed
  segment.

## 3. Hover clips: height can't be measured from the clip

A drone that hovers with a fixed gimbal produces no parallax. For DJI_20260715172627_0007 (54 m,
29° down), two independent cross-checks were run, using the measured f:

| Check | Result | Implied height above road |
| --- | --- | --- |
| Car detection-box width on the ground, calibrated at a known height (roundabout clip, 37° down: 2.44 m) | 2.35–2.41 m | about 55 m (within 3 % of the 54 m barometer) |
| Lane edge lines, from the median of 60 frames | 2-lane carriageway 7.40 m ± 1.7 % along its length | standard 7.0 m → about 51 m |

Both bracket the barometric value to within about 5 %, so it is used, and the dashboard flags it
as **barometric, not verifiable**. For an exact value, use **Setup → Height above the road →
From a known distance**: draw a length you have measured on the road. **Measure distance**
checks any length.

## 4. Speed estimator: not biased

On 117 tracks from the hover clip, the median of the 1 s-window speeds and a whole-track
constant-velocity fit agree to a ratio of 0.999 (IQR 0.989–1.011). Two changes were still made:
- The stored per-vehicle speed now uses the whole-track fit, with path length on a smoothed
  trajectory for curved tracks.
- Samples from boxes cut by the frame edge are excluded.

## 5. Effect on the processed videos

| Video | Before (avg / p85 / max, km/h) | After (avg / p85 / max, km/h) | Height used |
| --- | --- | --- | --- |
| DJI_20260715172627_0007 (arterial) | 47.1 / 58.5 / 87.2 | 41.4 / 50.0 / 68.6 | 54.0 m, barometric (cross-checked ±5 %) |
| Roundabout night (07-14) | 22.4 / 36.6 / 47.3 | 15.3 / 23.4 / 28.3 | 40.8 m, measured (parallax) |

## Remaining limits

- **Flat ground is assumed.** Roads on slopes, and flyovers, need a reference distance.
- **Absolute accuracy has not been validated against ground truth.** The final check is a
  GPS-logged test drive at known speeds: `eval/speed_validation.py`, accepting MAPE below 5 %.
- **Other drone models** use the 4:3 rule (about ±2 %) until measured with
  `tools/drone_selfcal.py rotation` on a clip where the gimbal tilts while the drone hovers.
