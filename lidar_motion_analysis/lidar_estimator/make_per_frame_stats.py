#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
import numpy as np


def flush(frame_id, time_sec, xs, ys):
    if len(xs) == 0:
        return None
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32)
    return {
        "frame_id": frame_id,
        "time_sec": time_sec,
        "n_roi": int(len(x)),
        "x_med": float(np.median(x)),
        "y_med": float(np.median(y)),
        "x_std": float(np.std(x)),
        "y_std": float(np.std(y)),
        "x_iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
        "y_iqr": float(np.quantile(y, 0.75) - np.quantile(y, 0.25)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True, help="scan_points.csv")
    ap.add_argument("--out_csv", default="per_frame_stats.csv")
    ap.add_argument("--x_band", type=float, default=0.60, help="ROI: |x|<x_band")
    ap.add_argument("--y_min", type=float, default=-6.0, help="ROI: y_min<y<y_max")
    ap.add_argument("--y_max", type=float, default=-0.2)
    args = ap.parse_args()

    in_csv = Path(args.in_csv)
    out_csv = Path(args.out_csv)

    records = []

    cur_frame = None
    cur_time = None
    xs, ys = [], []

    with in_csv.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            fid = int(row["frame_id"])
            if cur_frame is None:
                cur_frame = fid
                cur_time = float(row["time_sec"])

            if fid != cur_frame:
                rec = flush(cur_frame, cur_time, xs, ys)
                if rec is not None:
                    records.append(rec)
                cur_frame = fid
                cur_time = float(row["time_sec"])
                xs, ys = [], []

            x = float(row["x"])
            y = float(row["y"])
            if abs(x) < args.x_band and (args.y_min < y < args.y_max):
                xs.append(x)
                ys.append(y)

    rec = flush(cur_frame, cur_time, xs, ys)
    if rec is not None:
        records.append(rec)

    # write
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["frame_id", "time_sec", "n_roi", "x_med", "y_med", "x_std", "y_std", "x_iqr", "y_iqr"],
        )
        w.writeheader()
        for rec in records:
            w.writerow(rec)

    print(f"Saved: {out_csv} (frames={len(records)})")


if __name__ == "__main__":
    main()