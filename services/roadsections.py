"""Build out/<cam>/overlay/sections.json (the "Road density" layer) from the overlay data the
worker already wrote. Nothing is detected again; it also works for videos processed before
this feature.

    ./run.sh -m services.roadsections out/<cam>/overlay [--out file.json] [--bands 0.08 0.20]

The worker calls `build_file` in a background thread while it runs (so the layer appears
early) and once at the end with complete=True. See core/roadsections.py for the method.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

from core.roadsections import BANDS, SLOW_KMH, build
from services.overlay import chunk_name, read_chunk

log = logging.getLogger("roadsections")
FILE = "sections.json"


def _frames(overlay_dir: Path, chunks):
    for k in sorted(chunks):
        p = overlay_dir / chunk_name(k)
        try:
            data = read_chunk(p)
        except (OSError, ValueError, EOFError):
            continue                       # being replaced right now: skipped this time
        for i, rows in data["f"]:
            yield int(i), rows


def build_file(overlay_dir: str | Path, complete: bool = False, bands=BANDS, slice_m: float = 10.0,
               min_tracks: int = 3, out: str | Path | None = None, slow_kmh: float = SLOW_KMH,
               min_share: float = 0.05) -> dict | None:
    """Write sections.json atomically; returns its content (None if there is no overlay yet)."""
    d = Path(overlay_dir)
    try:
        index = json.loads((d / "index.json").read_bytes())
    except (OSError, ValueError):
        return None
    t0 = time.perf_counter()
    data = build(index, _frames(d, index.get("chunks", [])), bands, slice_m, min_tracks, complete, slow_kmh,
                 min_share)
    target = Path(out) if out else d / FILE
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(json.dumps(data, separators=(",", ":")).encode())
    os.replace(tmp, target)
    n = sum(len(e["sections"]) for e in data["epochs"])
    log.info("road sections: %d areas in %d epoch(s), %.1f s -> %s", n, len(data["epochs"]),
             time.perf_counter() - t0, target)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("overlay", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--bands", type=float, nargs=2, default=list(BANDS))
    ap.add_argument("--slice-m", type=float, default=10.0)
    ap.add_argument("--min-tracks", type=int, default=3)
    ap.add_argument("--min-share", type=float, default=0.05, help="flow arrows: hide smaller directions")
    ap.add_argument("--slow-kmh", type=float, default=SLOW_KMH,
                    help="slower than this = slow (red when the stretch is also packed)")
    ap.add_argument("--flight", metavar="CAMERA_ID", default=None,
                    help="also build the Flight map (services.flightmap) for this camera")
    ap.add_argument("--heat", type=str, default=None,
                    help="also build the Heatmap with these services.heatmap options (JSON)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    idx = a.overlay / "index.json"
    done = False
    try:
        done = bool(json.loads(idx.read_bytes()).get("done"))
    except (OSError, ValueError):
        pass
    if build_file(a.overlay, done, a.bands, a.slice_m, a.min_tracks, a.out, a.slow_kmh, a.min_share) is None:
        print(f"no overlay in {a.overlay}", file=sys.stderr)
        return 1
    if a.heat is not None:
        from services.heatmap import build_file as build_heat
        build_heat(a.overlay, done, a.out.parent if a.out else None, **json.loads(a.heat))
    if a.flight:
        from services.flightmap import build_file as build_flight
        from services.lanes import build_file as build_lanes
        build_flight(a.overlay, camera_id=a.flight)
        build_lanes(a.overlay, camera_id=a.flight)
    return 0


if __name__ == "__main__":
    sys.exit(main())
