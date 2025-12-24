import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from PIL import Image
import itertools

# Paths
INPUT_DIR = Path("gidai3-3/data/pasted_images")
OUTPUT_DIR = Path("gidai3-3/data/visualized_dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    # Find all png files
    png_files = sorted(list(INPUT_DIR.glob("*_pasted.png")))
    
    print(f"Found {len(png_files)} images to process.")
    
    # 1. First pass: Calculate global min/max for each metric
    global_stats = {
        'pos': {'min': np.inf, 'max': -np.inf},
        'vel': {'min': np.inf, 'max': -np.inf},
        'acc': {'min': np.inf, 'max': -np.inf}
    }
    
    # Helper to update stats
    def update_stats(col_name, stat_key, df):
        if col_name in df.columns:
            vals = df[col_name].dropna().values
            if len(vals) > 0:
                global_stats[stat_key]['min'] = min(global_stats[stat_key]['min'], np.min(vals))
                global_stats[stat_key]['max'] = max(global_stats[stat_key]['max'], np.max(vals))

    print("Calculating global statistics...")
    for png_path in png_files:
        csv_path = png_path.parent / (png_path.stem + "_pose.csv")
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                # Check column names
                if 'smooth_y' in df.columns: update_stats('smooth_y', 'pos', df)
                elif 'raw_y' in df.columns: update_stats('raw_y', 'pos', df)
                
                if 'vy' in df.columns: update_stats('vy', 'vel', df)
                if 'ay' in df.columns: update_stats('ay', 'acc', df)
            except:
                pass

    print(f"Global Stats: {global_stats}")

    # 2. Second pass: Generate plots
    for png_path in png_files:
        # Determine corresponding csv path
        csv_path = png_path.parent / (png_path.stem + "_pose.csv")
        
        if not csv_path.exists():
            print(f"Warning: CSV not found for {png_path.name}, skipping.")
            continue
            
        try:
            # Load Data
            img = Image.open(png_path).convert("L") # Grayscale
            img_arr = np.array(img)
            h, w = img_arr.shape
            
            df = pd.read_csv(csv_path)
            
            if len(df) != h:
                print(f"Warning: Dataframe length ({len(df)}) does not match image height ({h}) for {png_path.name}.")
            
            # Create Plot
            fig = plt.figure(figsize=(16, 12)) # Slightly larger for 1280px
            gs = fig.add_gridspec(1, 4, width_ratios=[3, 1, 1, 1])
            
            # 1. Image
            ax_img = fig.add_subplot(gs[0, 0])
            ax_img.imshow(img_arr, cmap='gray', aspect='auto')
            ax_img.set_title("Sonar Image")
            ax_img.set_xlabel("Width (px)")
            ax_img.set_ylabel("Height (px)")
            
            # Setup Y-axis for plots to match image (inverted, 0 at top)
            y_indices = np.arange(len(df))
            
            # Common plot function
            def plot_metric(ax, data, title, xlabel, color, stat_key):
                ax.plot(data, y_indices, color=color, linewidth=1.5)
                ax.set_title(title)
                ax.set_xlabel(xlabel)
                ax.invert_yaxis()
                ax.grid(True, linestyle=':', alpha=0.6)
                ax.set_ylim(h, 0)
                
                # Set fixed X limits based on global stats
                g_min = global_stats[stat_key]['min']
                g_max = global_stats[stat_key]['max']
                
                # Add margin
                margin = (g_max - g_min) * 0.1 if g_max != g_min else 1.0
                ax.set_xlim(g_min - margin, g_max + margin)

            # 2. Position Y
            ax_pos = fig.add_subplot(gs[0, 1], sharey=ax_img)
            plt.setp(ax_pos.get_yticklabels(), visible=False)
            if 'smooth_y' in df.columns:
                plot_metric(ax_pos, df['smooth_y'], "Lidar Y (Pos)", "Y (m)", 'tab:blue', 'pos')
            elif 'raw_y' in df.columns:
                plot_metric(ax_pos, df['raw_y'], "Lidar Y (Pos)", "Y (m)", 'tab:blue', 'pos')
            
            # 3. Velocity Y
            ax_vel = fig.add_subplot(gs[0, 2], sharey=ax_img)
            plt.setp(ax_vel.get_yticklabels(), visible=False)
            if 'vy' in df.columns:
                plot_metric(ax_vel, df['vy'], "Lidar Y (Vel)", "Vy (m/s)", 'tab:orange', 'vel')
                
            # 4. Acceleration Y
            ax_acc = fig.add_subplot(gs[0, 3], sharey=ax_img)
            plt.setp(ax_acc.get_yticklabels(), visible=False)
            if 'ay' in df.columns:
                plot_metric(ax_acc, df['ay'], "Lidar Y (Acc)", "Ay (m/s^2)", 'tab:green', 'acc')
            
            plt.tight_layout()
            
            # Save
            out_filename = png_path.name.replace(".png", "_visualized.png")
            out_path = OUTPUT_DIR / out_filename
            plt.savefig(out_path)
            plt.close(fig)
            
            print(f"Saved: {out_path}")
            
        except Exception as e:
            print(f"Error processing {png_path.name}: {e}")

    print("Done.")

if __name__ == "__main__":
    main()
