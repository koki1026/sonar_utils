#!/usr/bin/env python3
import argparse
from pathlib import Path
import csv
import numpy as np

from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore


def laserscan_to_xy(scan):
    ranges = np.asarray(scan.ranges, dtype=np.float32)

    finite = np.isfinite(ranges)
    in_range = (ranges >= scan.range_min) & (ranges <= scan.range_max)
    mask = finite & in_range

    if not np.any(mask):
        return np.empty((0, 2), dtype=np.float32)

    idx = np.nonzero(mask)[0].astype(np.float32)
    angles = scan.angle_min + idx * scan.angle_increment
    r = ranges[mask]

    x = r * np.cos(angles)
    y = r * np.sin(angles)
    return np.stack([x, y], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--topic", default="/scan")
    ap.add_argument("--out_csv", default="scan_points.csv")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=0)
    args = ap.parse_args()

    bag_path = Path(args.bag)
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_id", "time_sec", "point_id", "x", "y"])

        with Reader(str(bag_path)) as reader:
            conns = [c for c in reader.connections if c.topic == args.topic]
            if not conns:
                topics = sorted({c.topic for c in reader.connections})
                raise SystemExit(
                    f"Topic '{args.topic}' not found.\nAvailable:\n  " +
                    "\n  ".join(topics)
                )

            msgtype = conns[0].msgtype

            frame_id = 0
            for i, (conn, t, raw) in enumerate(reader.messages(connections=conns)):
                if i % args.every != 0:
                    continue

                scan = typestore.deserialize_cdr(raw, msgtype)
                xy = laserscan_to_xy(scan)

                t_sec = t * 1e-9
                for pid, (x, y) in enumerate(xy):
                    writer.writerow([frame_id, f"{t_sec:.6f}", pid, f"{x:.6f}", f"{y:.6f}"])

                frame_id += 1
                if args.max_frames and frame_id >= args.max_frames:
                    break

    print(f"Saved CSV: {args.out_csv}")


if __name__ == "__main__":
    main()
