"""Speed validation against GPS-logged test passes (spec section 10.7).

    ./run.sh -m eval.speed_validation out/<cam>/vehicles.csv passes.csv [--tolerance-s 3]

passes.csv: one row per test-car pass through the view:
    pass_ts,gps_kmh[,cls]
    2026-11-17T10:02:31+05:30,40.2,car
`pass_ts` = when the car was in the calibrated stretch (GPS logger time, synced to
the video clock). Each pass is matched to the finished track of the same class whose
end time is nearest (within the tolerance). Accept the camera when MAPE < 5%.
"""
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime

import numpy as np


def load_vehicles(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["median_kmh"]:
                rows.append((datetime.fromisoformat(r["end_ts"]), r["cls"], float(r["median_kmh"]),
                             int(r["track_id"])))
    return rows


def match(passes, vehicles, tol_s: float):
    used, out = set(), []
    for ts, gps, cls in passes:
        cands = [(abs((v[0] - ts).total_seconds()), i) for i, v in enumerate(vehicles)
                 if i not in used and (cls is None or v[1] == cls)]
        cands = [c for c in cands if c[0] <= tol_s]
        if not cands:
            out.append((ts, gps, None, None))
            continue
        _, i = min(cands)
        used.add(i)
        out.append((ts, gps, vehicles[i][2], vehicles[i][3]))
    return out


def report(matched) -> dict:
    ok = [(g, s) for _, g, s, _ in matched if s is not None]
    if not ok:
        return {"matched": 0, "unmatched": len(matched)}
    g, s = np.array(ok).T
    ape = np.abs(s - g) / g * 100
    return {"matched": len(ok), "unmatched": len(matched) - len(ok),
            "mape_pct": round(float(ape.mean()), 2), "p95_ape_pct": round(float(np.percentile(ape, 95)), 2),
            "bias_pct": round(float(((s - g) / g * 100).mean()), 2), "accept": bool(ape.mean() < 5.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vehicles_csv")
    ap.add_argument("passes_csv")
    ap.add_argument("--tolerance-s", type=float, default=3.0)
    a = ap.parse_args()
    passes = []
    with open(a.passes_csv) as f:
        for r in csv.DictReader(f):
            passes.append((datetime.fromisoformat(r["pass_ts"]), float(r["gps_kmh"]), r.get("cls") or None))
    matched = match(passes, load_vehicles(a.vehicles_csv), a.tolerance_s)
    print(f"{'pass_ts':<32} {'gps':>6} {'system':>7} {'err%':>6} track")
    for ts, g, s, tid in matched:
        err = f"{(s - g) / g * 100:+.1f}" if s is not None else "  -"
        print(f"{ts.isoformat():<32} {g:6.1f} {s if s is not None else float('nan'):7.1f} {err:>6} {tid}")
    r = report(matched)
    print(r)
    sys.exit(0 if r.get("accept") else 1)


if __name__ == "__main__":
    main()
