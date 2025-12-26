import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths
SIDESCAN_CSV = Path("/home/ktr/koki/gidai3-3/2025-12-17_23.16.46/sidescan.csv")
LIDAR_CSV = Path("/home/ktr/koki/lidar_motion_analysis/lidar_out.csv")
OUTPUT_PLOT = Path("sonar_utils/y_invert_no_offset.png")

def main():
    print("Loading sidescan data...")
    try:
        df_sonar = pd.read_csv(SIDESCAN_CSV)
        # Parse datetime
        df_sonar['datetime'] = pd.to_datetime(df_sonar['datetime'])
        # Convert to unix timestamp
        df_sonar['timestamp'] = df_sonar['datetime'].astype('int64') / 1e9
    except Exception as e:
        print(f"Error loading sidescan: {e}")
        return

    print("Loading lidar data...")
    try:
        df_lidar = pd.read_csv(LIDAR_CSV)
    except Exception as e:
        print(f"Error loading lidar: {e}")
        return

    # Invert Lidar Y
    lidar_y_inverted = df_lidar['raw_y'] * -1
    if 'smooth_y' in df_lidar.columns:
        lidar_smooth_y_inverted = df_lidar['smooth_y'] * -1

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color = 'tab:red'
    ax1.set_xlabel('Time (Unix Timestamp)')
    ax1.set_ylabel('Lidar Y (Inverted) [m]', color=color)
    ax1.plot(df_lidar['time'], lidar_y_inverted, color=color, label='Lidar Raw Y (Inverted)', alpha=0.6)
    
    if 'smooth_y' in df_lidar.columns:
         ax1.plot(df_lidar['time'], lidar_smooth_y_inverted, color='darkred', linestyle='--', label='Lidar Smooth Y (Inverted)')
    
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()

    color = 'tab:blue'
    ax2.set_ylabel('Sonar X (Global)', color=color) 
    ax2.plot(df_sonar['timestamp'], df_sonar['x'], color=color, label='Sonar X', alpha=0.6)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')

    plt.title("Lidar Y (Inverted) vs Sonar X (No Offset)")
    plt.grid(True, axis='x', linestyle=':', alpha=0.6)
    fig.tight_layout()
    
    plt.savefig(OUTPUT_PLOT)
    print(f"Plot saved to {OUTPUT_PLOT}")

if __name__ == "__main__":
    main()
