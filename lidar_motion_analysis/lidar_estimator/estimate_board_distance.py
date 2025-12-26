#!/usr/bin/env python3
import argparse
from pathlib import Path
import csv

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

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


def cluster_1d_by_y(xy, eps_y=0.08, min_pts=6):
    """
    ROI内点群を y だけで簡易クラスタリング（ソートして隣接差分で分割）
    return: list of arrays (cluster_xy)
    """
    if xy.shape[0] == 0:
        return []

    order = np.argsort(xy[:, 1])
    pts = xy[order]

    clusters = []
    start = 0
    for i in range(1, len(pts)):
        if abs(pts[i, 1] - pts[i - 1, 1]) > eps_y:
            c = pts[start:i]
            if len(c) >= min_pts:
                clusters.append(c)
            start = i
    c = pts[start:]
    if len(c) >= min_pts:
        clusters.append(c)

    return clusters


def pick_board_cluster(clusters, prev_dist=None, gate=0.25):
    if not clusters:
        return None, None

    best_idx = None
    best_score = -1e18
    best_dist = None

    for i, c in enumerate(clusters):
        y_med = float(np.median(c[:, 1]))
        dist = abs(y_med)

        x_med = float(np.median(c[:, 0]))
        x_std = float(np.std(c[:, 0]))
        n = len(c)

        # 連続性ゲート（prevがあるなら距離が飛ぶ候補は除外）
        if prev_dist is not None and abs(dist - prev_dist) > gate:
            continue

        # 板らしさスコア（重みは後で調整）
        score = (
            + 1.0 * n              # 点数多いほど良い
            - 20.0 * abs(x_med)    # y軸から離れるほど悪い（効きやすい）
            - 5.0 * x_std          # x方向に散るほど悪い
        )

        if score > best_score:
            best_score = score
            best_idx = i
            best_dist = dist

    if best_idx is None:
        return None, None
    return clusters[best_idx], float(best_dist)


def ema_filter(x, alpha=0.2):
    """指数移動平均（簡単な平滑化）"""
    y = np.zeros_like(x, dtype=np.float64)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--topic", default="/scan")
    ap.add_argument("--out_csv", default="board_distance.csv")

    # ROI
    ap.add_argument("--x_band", type=float, default=0.35, help="|x| < x_band")
    ap.add_argument("--y_min", type=float, default=-6.0)
    ap.add_argument("--y_max", type=float, default=-0.2)

    # clustering / tracking
    ap.add_argument("--eps_y", type=float, default=0.08)
    ap.add_argument("--min_pts", type=int, default=6)
    ap.add_argument("--gate", type=float, default=0.25, help="distance jump gate [m]")

    # downsample
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=0)

    # smoothing
    ap.add_argument("--ema_alpha", type=float, default=0.2)
    
    # plotting (windowed)
    ap.add_argument("--plot_window_sec", type=float, default=10.0, help="seconds per plot window")
    ap.add_argument("--plot_overlap_sec", type=float, default=0.0, help="overlap seconds between windows")
    ap.add_argument("--plot_dir", default="plots_10s", help="output directory for windowed plots")

    args = ap.parse_args()

    bag_path = Path(args.bag)
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    times = []
    dists = []

    with Reader(str(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == args.topic]
        if not conns:
            topics = sorted({c.topic for c in reader.connections})
            raise SystemExit(f"Topic '{args.topic}' not found.\nAvailable:\n  " + "\n  ".join(topics))

        msgtype = conns[0].msgtype

        prev_dist = None
        i = 0
        for conn, t, raw in tqdm(reader.messages(connections=conns), desc="Reading"):
            if i % args.every != 0:
                i += 1
                continue
            scan = typestore.deserialize_cdr(raw, msgtype)
            xy = laserscan_to_xy(scan)

            # ROI
            if xy.shape[0] > 0:
                m = (np.abs(xy[:, 0]) < args.x_band) & (xy[:, 1] > args.y_min) & (xy[:, 1] < args.y_max)
                roi = xy[m]
            else:
                roi = xy

            clusters = cluster_1d_by_y(roi, eps_y=args.eps_y, min_pts=args.min_pts)
            chosen, dist = pick_board_cluster(clusters, prev_dist=prev_dist, gate=args.gate)

            if dist is not None:
                # さらに強い外れ値抑止（prev_distがある時のみ）
                if prev_dist is not None and abs(dist - prev_dist) > args.gate:
                    # 欠測扱い：このフレームは捨てる（推奨）
                    i += 1
                    continue

                prev_dist = dist
                times.append(t * 1e-9)
                dists.append(dist)

            i += 1
            if args.max_frames and len(times) >= args.max_frames:
                break

    if len(times) < 5:
        raise SystemExit("Too few valid detections. Try relaxing ROI/eps/min_pts.")

    times = np.array(times, dtype=np.float64)
    dists = np.array(dists, dtype=np.float64)

    # smoothing then derivative
    d_smooth = ema_filter(dists, alpha=args.ema_alpha)
    dt = np.diff(times)
    v = np.diff(d_smooth) / np.maximum(dt, 1e-6)
    v = np.concatenate([[0.0], v])

    # save csv
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_sec", "dist_m_raw", "dist_m_smooth", "vel_mps"])
        for t, dr, ds, vv in zip(times, dists, d_smooth, v):
            w.writerow([f"{t:.6f}", f"{dr:.6f}", f"{ds:.6f}", f"{vv:.6f}"])

    print(f"Saved: {args.out_csv}")

    # quick plot
    import math

    def save_window_plots(times, dists, d_smooth, v, out_dir, window_sec=10.0, overlap_sec=0.0):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = times[0]
        t_rel = times - t0

        step = max(window_sec - overlap_sec, 1e-6)
        nwin = int(math.ceil((t_rel[-1] - t_rel[0]) / step))

        for w in range(nwin + 1):
            start = w * step
            end = start + window_sec

            m = (t_rel >= start) & (t_rel < end)
            if m.sum() < 2:
                continue

            tw = t_rel[m]
            dr = dists[m]
            ds = d_smooth[m]
            vw = v[m]

            # 距離（生+平滑）
            plt.figure()
            plt.plot(tw, dr, label="dist raw")
            plt.plot(tw, ds, label="dist smooth")
            plt.xlabel("time [s]")
            plt.ylabel("distance [m]")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / f"distance_{start:07.2f}_{end:07.2f}.png", dpi=150)
            plt.close()

            # 速度
            plt.figure()
            plt.plot(tw, vw, label="velocity")
            plt.xlabel("time [s]")
            plt.ylabel("velocity [m/s]")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / f"velocity_{start:07.2f}_{end:07.2f}.png", dpi=150)
            plt.close()
    
    save_window_plots(
        times=times,
        dists=dists,
        d_smooth=d_smooth,
        v=v,
        out_dir="plots_10s",
        window_sec=10.0,
        overlap_sec=0.0
    )
    print("Saved windowed plots to: plots_10s/")


if __name__ == "__main__":
    main()