#!/usr/bin/env python3
import argparse
import sys
import numpy as np
import csv
from pathlib import Path

# Add script directory to path to allow module imports even if run from elsewhere
sys.path.append(str(Path(__file__).parent))

from modules.geometry import laserscan_to_xy, cluster_1d_by_y, pick_board_cluster
from modules.rosbag_loader import get_scan_generator
from modules.plotting import save_plots, save_windowed_plots, plot_acceleration_and_points

def ema_filter(x, alpha=0.2):
    y = np.zeros_like(x, dtype=np.float64)
    if len(x) > 0:
        y[0] = x[0]
        for i in range(1, len(x)):
            y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y

def main():
    parser = argparse.ArgumentParser(description="LiDAR 2D Position/Velocity Analyzer")
    parser.add_argument("--bag", required=True, help="Path to input rosbag")
    parser.add_argument("--topic", default="/scan", help="LaserScan topic")
    parser.add_argument("--out_csv", default="lidar_motion.csv", help="Output CSV path")
    parser.add_argument("--out_plot_dir", default="plots", help="Output directory for plots")
    
    # Analysis params
    parser.add_argument("--x_band", type=float, default=0.5, help="ROI band width for X")
    parser.add_argument("--y_min", type=float, default=-8.0, help="ROI min Y")
    parser.add_argument("--y_max", type=float, default=-0.2, help="ROI max Y")
    parser.add_argument("--gate", type=float, default=0.5, help="Tracking gate distance [m]")
    
    # Smoothing
    parser.add_argument("--alpha", type=float, default=0.2, help="EMA smoothing factor")

    args = parser.parse_args()

    # Storage
    times = []
    positions = [] # [[x, y], ...]
    num_points_list = []

    # Tracking state
    prev_centroid = None

    # Process bag
    try:
        gen = get_scan_generator(args.bag, args.topic)
    except Exception as e:
        print(f"Error opening bag: {e}")
        sys.exit(1)

    print("Starting analysis...")
    for t, scan in gen:
        # 1. Convert to XY
        xy = laserscan_to_xy(scan)
        if xy.shape[0] == 0:
            continue

        # 2. ROI Filtering
        mask = (np.abs(xy[:, 0]) < args.x_band) & (xy[:, 1] > args.y_min) & (xy[:, 1] < args.y_max)
        roi = xy[mask]

        if roi.shape[0] < 3:
            continue

        # 3. Clustering
        clusters = cluster_1d_by_y(roi)
        
        # 4. Selection & Tracking
        target_cluster, centroid = pick_board_cluster(clusters, prev_pos=prev_centroid, gate=args.gate)

        if centroid is not None:
            prev_centroid = centroid
            times.append(t)
            positions.append(centroid)
            num_points_list.append(len(roi))

    if not times:
        print("No valid object tracks found.")
        sys.exit(0)

    # Convert to arrays
    times = np.array(times)
    positions = np.array(positions) # (N, 2)

    # Smooth positions
    pos_smooth = np.zeros_like(positions)
    pos_smooth[:, 0] = ema_filter(positions[:, 0], alpha=args.alpha)
    pos_smooth[:, 1] = ema_filter(positions[:, 1], alpha=args.alpha)

    # Calculate Velocity
    dt = np.diff(times)
    # Avoid div by zero
    dt = np.maximum(dt, 1e-6)
    
    v = np.zeros_like(positions)
    # v[1:] = diff(pos) / dt
    v[1:, 0] = np.diff(pos_smooth[:, 0]) / dt
    v[1:, 1] = np.diff(pos_smooth[:, 1]) / dt
    # Calculate Acceleration
    acc = np.zeros_like(positions)
    acc[1:, 0] = np.diff(v[:, 0]) / dt
    acc[1:, 1] = np.diff(v[:, 1]) / dt
    
    num_points = np.array(num_points_list)

    # Save CSV
    print(f"Saving to {args.out_csv}...")
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "raw_x", "raw_y", "smooth_x", "smooth_y", "vx", "vy", "ax", "ay", "num_points"])
        for i in range(len(times)):
            writer.writerow([
                f"{times[i]:.6f}",
                f"{positions[i, 0]:.6f}", f"{positions[i, 1]:.6f}",
                f"{pos_smooth[i, 0]:.6f}", f"{pos_smooth[i, 1]:.6f}",
                f"{v[i, 0]:.6f}", f"{v[i, 1]:.6f}",
                f"{acc[i, 0]:.6f}", f"{acc[i, 1]:.6f}",
                num_points[i]
            ])

    # Plots
    print(f"Saving plots to {args.out_plot_dir}...")
    save_plots(times, pos_smooth, v, args.out_plot_dir)
    plot_acceleration_and_points(times, acc, num_points, args.out_plot_dir)
    
    print("Saving windowed plots...")
    save_windowed_plots(times, pos_smooth, args.out_plot_dir)

    print("Done.")

if __name__ == "__main__":
    main()
