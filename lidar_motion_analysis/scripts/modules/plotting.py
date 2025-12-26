import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import math

def save_plots(times, positions, velocities, out_dir, prefix="lidar"):
    """
    Save 2D trajectory and velocity plots.
    times: (N,)
    positions: (N, 2) [x, y]
    velocities: (N, 2) [vx, vy]
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. 2D Trajectory (XY)
    plt.figure()
    plt.plot(positions[:, 0], positions[:, 1], '.-', label='Trajectory', alpha=0.5)
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Object Trajectory (2D)")
    plt.savefig(out_dir / f"{prefix}_trajectory.png", dpi=150)
    plt.close()

    # 2. X, Y vs Time
    plt.figure()
    plt.plot(times, positions[:, 0], label="X")
    plt.plot(times, positions[:, 1], label="Y")
    plt.xlabel("Time [s]")
    plt.ylabel("Position [m]")
    plt.grid(True)
    plt.legend()
    plt.title("Position Time Series")
    plt.savefig(out_dir / f"{prefix}_position_time.png", dpi=150)
    plt.close()

    # 3. Vx, Vy vs Time
    speed = np.hypot(velocities[:, 0], velocities[:, 1])
    plt.figure()
    plt.plot(times, velocities[:, 0], label="Vx")
    plt.plot(times, velocities[:, 1], label="Vy")
    plt.plot(times, speed, '--', label="Speed", alpha=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Velocity [m/s]")
    plt.grid(True)
    plt.legend()
    plt.title("Velocity Time Series")
    plt.savefig(out_dir / f"{prefix}_velocity_time.png", dpi=150)
    plt.close()

def save_windowed_plots(times, positions, out_dir, window_sec=10.0, overlap_sec=0.0):
    """
    Save position plots in split time windows.
    """
    out_dir = Path(out_dir) / "windowed_plots"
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
        pos_w = positions[m]
        
        plt.figure(figsize=(10, 6))
        plt.plot(tw, pos_w[:, 0], '.-', label="X")
        plt.plot(tw, pos_w[:, 1], '.-', label="Y")
        plt.xlabel(f"Time [s] (rel to {t0:.0f})")
        plt.ylabel("Position [m]")
        plt.title(f"Position (T={start:.1f} to {end:.1f}s)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        
        # Filename includes absolute timestamps for easier reference
        plt.savefig(out_dir / f"pos_{start:04.0f}_{end:04.0f}s.png", dpi=100)
        plt.close()

def plot_acceleration_and_points(times, acceleration, num_points, out_dir, prefix="lidar"):
    """
    Save Acceleration and Point Count plots.
    acceleration: (N, 2) [ax, ay]
    num_points: (N,)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Acceleration
    acc_mag = np.hypot(acceleration[:, 0], acceleration[:, 1])
    plt.figure()
    plt.plot(times, acceleration[:, 0], label="Ax")
    plt.plot(times, acceleration[:, 1], label="Ay")
    plt.plot(times, acc_mag, '--', label="Magnitude", alpha=0.7)
    plt.xlabel("Time [s]")
    plt.ylabel("Acceleration [m/s^2]")
    plt.grid(True)
    plt.legend()
    plt.title("Acceleration Time Series")
    plt.savefig(out_dir / f"{prefix}_acceleration_time.png", dpi=150)
    plt.close()

    # Point Counts
    plt.figure(figsize=(10, 5))
    plt.plot(times, num_points, '.-', markersize=3)
    plt.xlabel("Time [s]")
    plt.ylabel("Number of Points")
    plt.grid(True)
    plt.title("Number of Valid Points per Frame")
    plt.savefig(out_dir / f"{prefix}_num_points.png", dpi=150)
    plt.close()
