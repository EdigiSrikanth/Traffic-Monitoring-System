"""Tracking accuracy from MOTChallenge files (spec section 18).

    ./run.sh -m eval.mot_metrics gt.txt pred.txt [--iou 0.5]

Both files: frame,id,x,y,w,h,conf,... (1-based frames). GT rows with conf == 0
are ignored, as in MOTChallenge. Computes CLEAR-MOT (MOTA, MOTP, FP, FN, ID
switches) and identity metrics (IDF1, IDP, IDR). For HOTA, feed the same files to
TrackEval (github.com/JonathonLuiten/TrackEval); predictions come from
`services.worker --mot pred.txt`. Ground truth: annotate tracks in CVAT and export
"MOT 1.1".
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def load_mot(path: str, is_gt: bool = False) -> dict[int, np.ndarray]:
    """frame -> array[N, 5] of (id, x1, y1, x2, y2)."""
    frames: dict[int, list] = defaultdict(list)
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            fr, tid, x, y, w, h = int(float(p[0])), int(float(p[1])), *map(float, p[2:6])
            if is_gt and len(p) > 6 and float(p[6]) == 0:
                continue
            frames[fr].append((tid, x, y, x + w, y + h))
    return {k: np.array(v, float) for k, v in frames.items()}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def evaluate(gt: dict[int, np.ndarray], pred: dict[int, np.ndarray], thr: float = 0.5) -> dict:
    n_gt = n_pred = fp = fn = idsw = 0
    iou_sum, matches = 0.0, 0
    last_match: dict[int, int] = {}            # gt id -> pred id it was last matched to
    pair_count: dict[tuple[int, int], int] = defaultdict(int)
    gt_count: dict[int, int] = defaultdict(int)
    pred_count: dict[int, int] = defaultdict(int)

    for fr in sorted(set(gt) | set(pred)):
        g = gt.get(fr, np.zeros((0, 5)))
        p = pred.get(fr, np.zeros((0, 5)))
        n_gt += len(g); n_pred += len(p)
        for row in g: gt_count[int(row[0])] += 1
        for row in p: pred_count[int(row[0])] += 1
        iou = iou_matrix(g[:, 1:], p[:, 1:])

        # identity matches: every pair overlapping above threshold (for IDF1)
        for i, j in zip(*np.where(iou >= thr)):
            pair_count[(int(g[i, 0]), int(p[j, 0]))] += 1

        # CLEAR-MOT: keep last frame's correspondences when still valid, then Hungarian
        matched_g, matched_p = set(), set()
        pid_index = {int(p[j, 0]): j for j in range(len(p))}
        for i in range(len(g)):
            gid = int(g[i, 0])
            j = pid_index.get(last_match.get(gid, -1))
            if j is not None and j not in matched_p and iou[i, j] >= thr:
                matched_g.add(i); matched_p.add(j)
                iou_sum += iou[i, j]; matches += 1
        rest_g = [i for i in range(len(g)) if i not in matched_g]
        rest_p = [j for j in range(len(p)) if j not in matched_p]
        if rest_g and rest_p:
            sub = iou[np.ix_(rest_g, rest_p)]
            rows, cols = linear_sum_assignment(-sub)
            for r, c in zip(rows, cols):
                if sub[r, c] < thr:
                    continue
                i, j = rest_g[r], rest_p[c]
                gid, pid = int(g[i, 0]), int(p[j, 0])
                if gid in last_match and last_match[gid] != pid:
                    idsw += 1
                last_match[gid] = pid
                matched_g.add(i); matched_p.add(j)
                iou_sum += iou[i, j]; matches += 1
        fn += len(g) - len(matched_g)
        fp += len(p) - len(matched_p)

    # IDF1: one-to-one assignment of GT ids to predicted ids maximising shared frames
    gids, pids = sorted(gt_count), sorted(pred_count)
    idtp = 0
    if gids and pids:
        gi = {g: i for i, g in enumerate(gids)}; pi = {p: i for i, p in enumerate(pids)}
        M = np.zeros((len(gids), len(pids)))
        for (g_, p_), n in pair_count.items():
            M[gi[g_], pi[p_]] = n
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    idf1 = 2 * idtp / (n_gt + n_pred) if (n_gt + n_pred) else 0.0
    return {
        "gt_boxes": n_gt, "pred_boxes": n_pred, "gt_ids": len(gids), "pred_ids": len(pids),
        "MOTA": round(1 - (fn + fp + idsw) / n_gt, 4) if n_gt else None,
        "MOTP_iou": round(iou_sum / matches, 4) if matches else None,
        "IDF1": round(idf1, 4),
        "IDP": round(idtp / n_pred, 4) if n_pred else None,
        "IDR": round(idtp / n_gt, 4) if n_gt else None,
        "FP": fp, "FN": fn, "ID_switches": idsw,
        "recall": round(1 - fn / n_gt, 4) if n_gt else None,
        "precision": round(1 - fp / n_pred, 4) if n_pred else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt")
    ap.add_argument("pred")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    print(json.dumps(evaluate(load_mot(a.gt, True), load_mot(a.pred), a.iou), indent=2))


if __name__ == "__main__":
    main()
