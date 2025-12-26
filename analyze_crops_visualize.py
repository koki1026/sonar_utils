import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sonarlight import Sonar

# Paths
SIDESCAN_SL3 = Path("/home/ktr/koki/gidai3-3/Sonar_2025-12-17_23.16.46.sl3") # Using SL3 directly to get timestamp mapping
Y1_LIST_CSV = Path("/home/ktr/koki/gidai3-3/y1_list.csv")
LIDAR_CSV = Path("/home/ktr/koki/lidar_motion_analysis/lidar_out.csv")
OUTPUT_PLOT = Path("sonar_utils/extraction_overlay.png")

def main():
    print("Loading data...")
    try:
        sl3 = Sonar(str(SIDESCAN_SL3))
        df_sonar_all = sl3.df
        # Parse datetime -> timestamp
        # df_sonar_all['datetime'] is already datetime64 usually, or object
        if not np.issubdtype(df_sonar_all['datetime'].dtype, np.datetime64):
             df_sonar_all['datetime'] = pd.to_datetime(df_sonar_all['datetime'])
        
        sonar_timestamps = df_sonar_all['datetime'].astype('int64') / 1e9
        
        df_lidar = pd.read_csv(LIDAR_CSV)
        df_y1 = pd.read_csv(Y1_LIST_CSV)
        
        # Calculate ratio
        img = sl3.image("sidescan")
        ratio = len(df_sonar_all) / img.shape[0]
        print(f"Dataframe/Image Ratio: {ratio:.4f}")
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Invert Lidar Y as per sync
    # Also apply 0 offset (Lidar Time = Sonar Time)
    lidar_time = df_lidar['time']
    lidar_y_inverted = -1 * df_lidar['raw_y']
    
    # Plot
    fig, ax1 = plt.subplots(figsize=(15, 8))

    color = 'tab:blue'
    ax1.set_xlabel('Time (Unix Timestamp)')
    ax1.set_ylabel('Lidar Y (Inverted) [m]', color=color)
    ax1.plot(lidar_time, lidar_y_inverted, color=color, label='Lidar Raw Y (Inverted)', alpha=0.5, linewidth=1)
    
    # Highlight extracted regions
    rects = []
    
    y_vals_in_crops = []
    
    print("Analyzing crops with scaling...")
    for idx, row in df_y1.iterrows():
        y_start_img = int(row['y_start'])
        y_stop_img = int(row['y_stop'])
        
        # Scale to DF indices
        y_start = int(y_start_img * ratio)
        y_stop = int(y_stop_img * ratio)
        
        # Get time range
        # Check bounds
        y_start = max(0, y_start)
        y_stop = min(len(sonar_timestamps), y_stop)
        
        if y_start >= y_stop:
            continue
            
        t_start = sonar_timestamps.iloc[y_start]
        t_stop = sonar_timestamps.iloc[y_stop-1]
        
        # Extract Lidar values in this range
        mask = (lidar_time >= t_start) & (lidar_time <= t_stop)
        vals = lidar_y_inverted[mask]
        
        if len(vals) > 0:
            y_vals_in_crops.extend(vals)
            # Add span
            ax1.axvspan(t_start, t_stop, color='yellow', alpha=0.3)
            
            # Optional: Plot a marker at mean
            # ax1.scatter(np.mean([t_start, t_stop]), vals.mean(), color='orange', s=10)

    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Also plot Sonar X if possible?
    # But user asked about raw_y variation mostly.
    # Let's add Sonar X on dual axis to see if it is constant in those regions.
    
    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel('Sonar X (Global)', color=color2)
    # Plot Sonar X only for reference
    # We can plot the whole trajectory
    ax2.plot(sonar_timestamps, df_sonar_all['x'], color=color2, label='Sonar X', alpha=0.5, linewidth=1, linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Check variation of Sonar X in crops
    sonar_x_vals_in_crops = []
    for idx, row in df_y1.iterrows():
        y_start = int(row['y_start'])
        y_stop = int(row['y_stop'])
        if y_stop <= len(df_sonar_all):
             xs = df_sonar_all['x'].iloc[y_start:y_stop]
             sonar_x_vals_in_crops.extend(xs)

    # Statistics
    y_std = np.std(y_vals_in_crops)
    x_std = np.std(sonar_x_vals_in_crops)
    
    plt.title(f"Lidar Y (Inverted) vs Time with Extracted Regions (Yellow Highlight)\nLidar Y variation in crops (std): {y_std:.3f}m | Sonar X variation in crops (std): {x_std:.3f}")
    
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT)
    print(f"Plot saved to {OUTPUT_PLOT}")
    print(f"Lidar Y Stats in Crops: Mean={np.mean(y_vals_in_crops):.3f}, Std={y_std:.3f}, Min={np.min(y_vals_in_crops):.3f}, Max={np.max(y_vals_in_crops):.3f}")
    print(f"Sonar X Stats in Crops: Mean={np.mean(sonar_x_vals_in_crops):.3f}, Std={x_std:.3f}, Min={np.min(sonar_x_vals_in_crops):.3f}, Max={np.max(sonar_x_vals_in_crops):.3f}")

if __name__ == "__main__":
    main()
