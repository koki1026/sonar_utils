#!/usr/bin/env python3
import argparse
from sonarlight import Sonar
from pathlib import Path
import numpy as np
from PIL import Image
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sl3", required=True, help="Path to SL3 file")
    parser.add_argument("--duration", type=float, default=70.0, help="Duration in seconds to visualize")
    parser.add_argument("--out", default="sonar_initial.png", help="Output image path")
    args = parser.parse_args()

    print(f"Loading {args.sl3}...")
    sl3 = Sonar(args.sl3)
    
    # Calculate timestamps
    df = sl3.df
    # Filter for sidescan only to match image rows
    df = df[df['survey'] == 'sidescan']
    
    t0 = df['datetime'].iloc[0]
    dt_seconds = (df['datetime'] - t0).dt.total_seconds().to_numpy()
    
    # Find index
    idx = np.searchsorted(dt_seconds, args.duration)
    if idx >= len(df):
        idx = len(df) - 1
    
    print(f"Duration {args.duration}s matches row index {idx}")
    
    # Get image
    img = sl3.image("sidescan")
    
    # Crop (Rows match dataframe index usually 1:1 in sonarlight? Need to verify shape)
    # sonarlight.image("sidescan") returns (Scale, Time) or (Time, Scale)?
    # Usually it's (Time, Samples). Let's check shape.
    h, w = img.shape
    print(f"Image shape: {h}x{w}, Rows in DF: {len(df)}")
    
    # If h ~= len(df), then axis 0 is time.
    if abs(h - len(df)) > 100:
        print("Warning: Image height and DF length mismatch significantly. Assuming axis 0 is time regardless.")
    
    img_cropped = img[:idx, :]
    
    # Save
    # Create output dir if needed
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to image (uint8) if not already
    if img_cropped.dtype != np.uint8:
        # Normalize to 0-255
        img_norm = (img_cropped - img_cropped.min()) / (img_cropped.max() - img_cropped.min()) * 255
        img_cropped = img_norm.astype(np.uint8)
    
    # Flip if necessary (Sonarlight might return bottom-up? Usually top-down)
    # Let's save as is first.
    
    Image.fromarray(img_cropped).save(out_path)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    main()
