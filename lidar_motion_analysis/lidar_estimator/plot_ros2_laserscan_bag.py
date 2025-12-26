#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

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


def save_chunk_image(points_xy, out_path, xlim, ylim, title):
    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.grid(True)

    # LiDAR原点
    ax.scatter([0], [0], s=30)

    if points_xy.shape[0] > 0:
        # 点を重ねて密度を見る（デフォルト色・小さい点）
        ax.scatter(points_xy[:, 0], points_xy[:, 1], s=1)

    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True, help="rosbag2 directory path")
    ap.add_argument("--topic", default="/scan", help="LaserScan topic")
    ap.add_argument("--out_dir", default="./lidar_viz", help="output dir")
    ap.add_argument("--every", type=int, default=1, help="use every Nth message")
    ap.add_argument("--xlim", type=float, default=10.0)
    ap.add_argument("--ylim", type=float, default=10.0)
    ap.add_argument("--max_msgs", type=int, default=0, help="0=no limit")

    # ★追加：10秒ごとにまとめて画像化
    ap.add_argument("--chunk_sec", type=float, default=0.0,
                    help=">0: aggregate scans into chunk images of this duration (seconds). "
                         "0: per-frame images (default)")
    ap.add_argument("--chunk_max_points", type=int, default=800_000,
                    help="safety cap: downsample if too many points in a chunk")

    args = ap.parse_args()

    bag_path = Path(args.bag)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    typestore = get_typestore(Stores.ROS2_HUMBLE)

    with Reader(str(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == args.topic]
        if not conns:
            topics = sorted({c.topic for c in reader.connections})
            raise SystemExit(
                f"Topic '{args.topic}' not found.\nAvailable topics:\n  " + "\n  ".join(topics)
            )
        msgtype = conns[0].msgtype

        if args.chunk_sec <= 0:
            # ====== 従来：フレームごと保存 ======
            k = 0
            i = 0
            for conn, t, raw in tqdm(reader.messages(connections=conns), desc="Rendering frames"):
                if i % args.every != 0:
                    i += 1
                    continue

                scan = typestore.deserialize_cdr(raw, msgtype)
                xy = laserscan_to_xy(scan)

                out_path = out_dir / f"frame_{k:06d}.png"
                title = f"{args.topic} frame={k:06d} t_ns={t}"
                save_chunk_image(xy, out_path, args.xlim, args.ylim, title)

                k += 1
                i += 1
                if args.max_msgs and k >= args.max_msgs:
                    break

            print(f"Saved {k} frame images to: {out_dir}")
            return

        # ====== ★追加：チャンクごと保存 ======
        chunk_idx = 0
        i = 0

        t0 = None  # ns
        pts_list = []

        def flush_chunk(t_start_ns, t_end_ns, pts_list, chunk_idx):
            if not pts_list:
                return
            pts = np.concatenate(pts_list, axis=0) if len(pts_list) > 1 else pts_list[0]

            # safety: 点数が多すぎると重いので間引き
            if pts.shape[0] > args.chunk_max_points:
                step = int(np.ceil(pts.shape[0] / args.chunk_max_points))
                pts = pts[::step]

            out_path = out_dir / f"chunk_{chunk_idx:04d}_{t_start_ns}_{t_end_ns}.png"
            title = f"{args.topic} chunk={chunk_idx:04d}  [{(t_start_ns)*1e-9:.3f}s - {(t_end_ns)*1e-9:.3f}s]"
            save_chunk_image(pts, out_path, args.xlim, args.ylim, title)

        chunk_ns = int(args.chunk_sec * 1e9)

        for conn, t, raw in tqdm(reader.messages(connections=conns), desc="Rendering chunks"):
            if i % args.every != 0:
                i += 1
                continue

            if t0 is None:
                t0 = t

            # チャンク境界を超えたら保存
            if t - t0 >= chunk_ns:
                flush_chunk(t0, t, pts_list, chunk_idx)
                chunk_idx += 1
                t0 = t
                pts_list = []

            scan = typestore.deserialize_cdr(raw, msgtype)
            xy = laserscan_to_xy(scan)
            if xy.shape[0] > 0:
                pts_list.append(xy)

            i += 1
            if args.max_msgs and i >= args.max_msgs:
                break

        # 最後のチャンク
        if t0 is not None and pts_list:
            flush_chunk(t0, t, pts_list, chunk_idx)

        print(f"Saved chunk images to: {out_dir}")


if __name__ == "__main__":
    main()
