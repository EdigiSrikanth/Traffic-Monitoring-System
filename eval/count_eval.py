"""Line-count accuracy against a manual count (spec section 18).

    ./run.sh -m eval.count_eval out/<cam>/crossings.csv gt_counts.csv

gt_counts.csv (two people count, then reconcile):
    line_id,direction,cls,count
    stopline_a,in,car,412
Targets: total error <= 3 %, each major class (car, motorcycle, bus, truck, auto_rickshaw) <= 5 %.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict

MAJOR = {"car", "motorcycle", "bus", "truck", "auto_rickshaw"}


def load_pred(crossings_csv: str) -> dict[tuple[str, str, str], int]:
    out: dict[tuple[str, str, str], int] = defaultdict(int)
    with open(crossings_csv) as f:
        for r in csv.DictReader(f):
            out[(r["line_id"], r["direction"], r["cls"])] += 1
    return out


def load_gt(path: str) -> dict[tuple[str, str, str], int]:
    with open(path) as f:
        return {(r["line_id"], r["direction"], r["cls"]): int(r["count"]) for r in csv.DictReader(f)}


def compare(pred: dict, gt: dict) -> dict:
    rows = []
    for k in sorted(set(pred) | set(gt)):
        g, p = gt.get(k, 0), pred.get(k, 0)
        rows.append({"line_id": k[0], "direction": k[1], "cls": k[2], "gt": g, "pred": p,
                     "error_pct": round(100 * (p - g) / g, 2) if g else None})
    by_cls: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cls[r["cls"]][0] += r["gt"]; by_cls[r["cls"]][1] += r["pred"]
    cls_err = {c: round(100 * abs(p - g) / g, 2) if g else None for c, (g, p) in by_cls.items()}
    tg, tp = sum(r["gt"] for r in rows), sum(r["pred"] for r in rows)
    total_err = round(100 * abs(tp - tg) / tg, 2) if tg else None
    ok_cls = all(e is not None and e <= 5 for c, e in cls_err.items() if c in MAJOR and by_cls[c][0] >= 20)
    return {"rows": rows, "class_abs_error_pct": cls_err, "total_gt": tg, "total_pred": tp,
            "total_abs_error_pct": total_err,
            "accept": bool(total_err is not None and total_err <= 3 and ok_cls)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crossings_csv")
    ap.add_argument("gt_counts_csv")
    a = ap.parse_args()
    r = compare(load_pred(a.crossings_csv), load_gt(a.gt_counts_csv))
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
    for row in r["rows"]:
        print(f"{row['line_id']:<16} {row['direction']:<4} {row['cls']:<14} gt={row['gt']:<5} pred={row['pred']:<5} "
              f"err={row['error_pct']}%")
    sys.exit(0 if r["accept"] else 1)


if __name__ == "__main__":
    main()
