import pandas as pd
import numpy as np
from pathlib import Path

# Paths
SIDESCAN_CSV = Path("/home/ktr/koki/gidai3-3/2025-12-17_23.16.46/sidescan.csv")
LIDAR_CSV = Path("/home/ktr/koki/lidar_motion_analysis/lidar_out.csv")

def main():
    print("Loading data...")
    try:
        df_sonar = pd.read_csv(SIDESCAN_CSV)
        df_sonar['datetime'] = pd.to_datetime(df_sonar['datetime'])
        df_sonar['timestamp'] = df_sonar['datetime'].astype('int64') / 1e9
        
        df_lidar = pd.read_csv(LIDAR_CSV)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Prepare signals
    # Resample to common timeline for correlation
    # Use 10Hz grid (0.1s step)
    t_min = max(df_sonar['timestamp'].min(), df_lidar['time'].min())
    t_max = min(df_sonar['timestamp'].max(), df_lidar['time'].max())
    
    print(f"Common time range: {t_min:.2f} to {t_max:.2f} (Duration: {t_max-t_min:.2f}s)")
    
    if t_max <= t_min:
        print("No overlap in time ranges!")
        return

    t_grid = np.arange(t_min, t_max, 0.1)
    
    # Interpolate Sonar X
    # Sonar X is the target
    sonar_vals = np.interp(t_grid, df_sonar['timestamp'], df_sonar['x'])
    
    # Interpolate Lidar Y (Inverted)
    lidar_col = 'smooth_y' if 'smooth_y' in df_lidar.columns else 'raw_y'
    print(f"Using Lidar column: {lidar_col}")
    
    lidar_vals = np.interp(t_grid, df_lidar['time'], df_lidar[lidar_col])
    lidar_vals_inverted = -1 * lidar_vals
    
    # Normalize signals (zero mean, unit variance) for valid correlation coef
    sonar_norm = (sonar_vals - np.mean(sonar_vals)) / np.std(sonar_vals)
    lidar_norm = (lidar_vals_inverted - np.mean(lidar_vals_inverted)) / np.std(lidar_vals_inverted)
    
    # Cross correlation using numpy
    correlation = np.correlate(sonar_norm, lidar_norm, mode='full')
    
    # Lags for numpy correlate 'full':
    # lags range from -(len(lidar)-1) to (len(sonar)-1) ?? 
    # Wait, numpy correlate 'full' returns len(a)+len(b)-1
    # Index of 0 lag is at len(lidar_norm) - 1
    
    zero_lag_idx = len(lidar_norm) - 1
    lags = np.arange(len(correlation)) - zero_lag_idx
    lag_seconds = lags * 0.1 # convert lag index to seconds
    
    # Find max correlation
    max_idx = np.argmax(correlation)
    max_corr = correlation[max_idx] / len(t_grid) # normalize by length roughly
    best_lag = lag_seconds[max_idx]
    
    print(f"\n--- Analysis Results ---")
    print(f"Maximum Correlation: {max_corr:.4f}")
    print(f"Optimal Lag (Sonar - Lidar): {best_lag:.2f} seconds")
    print(f"(Positive lag means Lidar signal needs to be shifted forward/right to match Sonar)")
    
    # Check correlation at 0 offset and 14.5 offset for comparison
    def get_corr_at_lag(target_lag):
        idx = np.argmin(np.abs(lag_seconds - target_lag))
        val = correlation[idx] / len(t_grid)
        return val

    corr_0 = get_corr_at_lag(0.0)
    corr_14_5 = get_corr_at_lag(14.5)
    
    print(f"Correlation at 0.0s offset: {corr_0:.4f}")
    print(f"Correlation at 14.5s offset: {corr_14_5:.4f}")

if __name__ == "__main__":
    main()
