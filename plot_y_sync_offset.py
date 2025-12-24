import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths
SIDESCAN_CSV = Path("/home/ktr/koki/gidai3-3/2025-12-17_23.16.46/sidescan.csv")
LIDAR_CSV = Path("/home/ktr/koki/lidar_motion_analysis/lidar_out.csv")
OUTPUT_PLOT = Path("sonar_utils/y_position_sync_offset.png")

OFFSET = 14.5  # Seconds to shift Lidar to match Sonar (Lidar + Offset = Sonar)

def main():
    print("Loading sidescan data...")
    try:
        df_sonar = pd.read_csv(SIDESCAN_CSV)
        # Parse datetime
        df_sonar['datetime'] = pd.to_datetime(df_sonar['datetime'])
        # Convert to unix timestamp
        df_sonar['timestamp'] = df_sonar['datetime'].astype('int64') / 1e9
        print(f"Sonar data loaded: {len(df_sonar)}")
    except Exception as e:
        print(f"Error loading sidescan: {e}")
        return

    print("Loading lidar data...")
    try:
        df_lidar = pd.read_csv(LIDAR_CSV)
        print(f"Lidar data loaded: {len(df_lidar)}")
    except Exception as e:
        print(f"Error loading lidar: {e}")
        return

    # Plot
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Apply Offset to Lidar Time for visualization
    # We assume Lidar_Time = Sonar_Time - 14.5
    # So to align them on the Sonar_Time axis, we plot Lidar at Lidar_Time + 14.5
    lidar_time_shifted = df_lidar['time'] + OFFSET

    color = 'tab:red'
    ax1.set_xlabel('Time (Unix Timestamp) [Sonar Reference]')
    ax1.set_ylabel('Lidar Y (m)', color=color)
    ax1.plot(lidar_time_shifted, df_lidar['raw_y'], color=color, label=f'Lidar Raw Y (Shifted +{OFFSET}s)', alpha=0.6)
    
    if 'smooth_y' in df_lidar.columns:
         ax1.plot(lidar_time_shifted, df_lidar['smooth_y'], color='darkred', linestyle='--', label='Lidar Smooth Y')
    
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.legend(loc='upper left')

    ax2 = ax1.twinx()

    color = 'tab:blue'
    ax2.set_ylabel('Sonar X (Global)', color=color) 
    ax2.plot(df_sonar['timestamp'], df_sonar['x'], color=color, label='Sonar X', alpha=0.6)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.legend(loc='upper right')

    plt.title(f"Lidar Y vs Sonar X (Sync Offset {OFFSET}s)")
    plt.grid(True, axis='x', linestyle=':', alpha=0.6)
    fig.tight_layout()
    
    plt.savefig(OUTPUT_PLOT)
    print(f"Plot saved to {OUTPUT_PLOT}")

if __name__ == "__main__":
    main()
