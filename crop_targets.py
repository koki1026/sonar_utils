import os
import glob
from pathlib import Path
import pandas as pd
import cv2
import numpy as np

# Configuration (Replicated from server.py, but simplified for script usage)
# Adjust these paths if necessary
BASE_POOL_DIR = Path("/home/koki22/make_data/pool")

DATASETS_CONFIG = {
    "gidai3-1 (Left)": {
        "csv_path": BASE_POOL_DIR / "2025-12-17_22.12.15/bounding_box_wight.csv",
        "img_dir": BASE_POOL_DIR / "gidai3-1/data/pasted_images_left",
        "output_dir": BASE_POOL_DIR / "gidai3-1/data/cropped_targets",
        "side_filter": "left"
    },
    "gidai3-1 (Right)": {
        "csv_path": BASE_POOL_DIR / "2025-12-17_22.12.15/bounding_box_wight.csv",
        "img_dir": BASE_POOL_DIR / "gidai3-1/data/pasted_images_right",
        "output_dir": BASE_POOL_DIR / "gidai3-1/data/cropped_targets",
        "side_filter": "right"
    },
    "gidai3-2": {
        # Note: gidai3-2 csv was missing, supposedly created now at ...
        # But wait, did we create it in 2025-12-17_22.52.22 or directly in gidai3-2?
        # server.py logic: bbox_path = y1_list_path.parent / "bounding_box_wight.csv"
        # y1_list_path for gidai3-2 was .../2025-12-17_22.52.22/y1_list_wight.csv (which was missing)
        # But handle_csv saves to bbox_path.
        # Let's assume the user successfully used the tool and saved it.
        "csv_path": BASE_POOL_DIR / "2025-12-17_22.52.22/bounding_box_wight.csv",
        "img_dir": BASE_POOL_DIR / "gidai3-2/data/pasted_images_right",
        "output_dir": BASE_POOL_DIR / "gidai3-2/data/cropped_targets",
        "side_filter": "right"
    },
    "gidai3-3": {
        "csv_path": BASE_POOL_DIR / "2025-12-17_23.16.46/bounding_box_wight.csv",
        "img_dir": BASE_POOL_DIR / "gidai3-3/data/pasted_images_right",
        "output_dir": BASE_POOL_DIR / "gidai3-3/data/cropped_targets",
        "side_filter": "right"
    },
    "gidai3-4": {
        "csv_path": BASE_POOL_DIR / "2025-12-17_23.43.25/bounding_box_wight.csv",
        "img_dir": BASE_POOL_DIR / "gidai3-4/data/pasted_images_right",
        "output_dir": BASE_POOL_DIR / "gidai3-4/data/cropped_targets",
        "side_filter": "right"
    }
}

CANVAS_HEIGHT = 1280

def get_image_chunk(img_dir, target_y):
    """
    Finds the image chunk that contains the target_y.
    Assumes image naming convention: all_y{START}_*.png
    The image covers range [START, START + CANVAS_HEIGHT]
    BUT note app.js logic: scan = y_start + (CANVAS_HEIGHT - pixelY)
    Max scan (at pixel 0) = y_start + 1280
    Min scan (at pixel 1280) = y_start
    So the image covers scan lines [y_start, y_start + 1280]
    """
    # Get all images and their start Ys
    files = list(img_dir.glob("all_y*.png"))
    chunks = []
    for f in files:
        try:
            parts = f.stem.split('_')
            # filename: all_y1280_right.png => parts: ['all', 'y1280', 'right']
            y_start = int(parts[1].replace('y', ''))
            chunks.append((y_start, f))
        except:
            continue
    
    chunks.sort(key=lambda x: x[0])
    
    # Find the chunk where y_start <= target_y <= y_start + CANVAS_HEIGHT
    # Since we want to capture the whole range, we should find the chunk that best covers the center of the target?
    # Or just based on y_start of the target.
    
    for y_start, f_path in chunks:
        if y_start <= target_y <= y_start + CANVAS_HEIGHT:
            return y_start, f_path
            
    return None, None

def process_dataset(name, config):
    print(f"Processing {name}...")
    csv_path = config['csv_path']
    img_dir = config['img_dir']
    output_dir = config['output_dir']
    side_filter = config.get('side_filter')
    
    if not csv_path.exists():
        print(f"  Skipping: CSV not found at {csv_path}")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  Error reading CSV: {e}")
        return

    # Filter by side if 'side' column exists and side_filter is set
    if side_filter and 'side' in df.columns:
        df = df[df['side'] == side_filter]
    
    if len(df) == 0:
        print("  No rows to process.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    
    count = 0
    for index, row in df.iterrows():
        try:
            obj_id = row['id']
            # Default to 0 if not present
            label = row.get('label', 0) 
            
            y_start_scan = row['y_start']
            y_stop_scan = row['y_stop']
            x_min = int(row['x_min'])
            x_max = int(row['x_max'])
            
            if x_min == 0 and x_max == 0:
                 # Skip unannotated
                continue

            # Ensure x order
            left = min(x_min, x_max)
            right = max(x_min, x_max)
            
            # Find image check based on y_start_scan
            chunk_start, img_path = get_image_chunk(img_dir, y_start_scan)
            
            if not img_path:
                print(f"  Image chunk not found for ID {obj_id} (y={y_start_scan})")
                continue
                
            # Load Image
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  Failed to load image: {img_path}")
                continue
            
            # Calculate Pixel Coords
            # pixelY = CANVAS_HEIGHT - (scan - chunk_start)
            # Clip between 0 and CANVAS_HEIGHT
            
            p1 = CANVAS_HEIGHT - (y_start_scan - chunk_start)
            p2 = CANVAS_HEIGHT - (y_stop_scan - chunk_start)
            
            top = int(min(p1, p2))
            bottom = int(max(p1, p2))
            
            # Clamp
            top = max(0, min(CANVAS_HEIGHT, top))
            bottom = max(0, min(CANVAS_HEIGHT, bottom))
            
            if top >= bottom:
                print(f"  Invalid Y range for ID {obj_id}: top={top}, bottom={bottom}")
                continue
            
            # Crop
            # img shape: (H, W, C)
            crop = img[top:bottom, left:right]
            
            if crop.size == 0:
                print(f"  Empty crop for ID {obj_id}")
                continue
                
            out_name = f"{obj_id}_{label}.png"
            cv2.imwrite(str(output_dir / out_name), crop)
            count += 1
            
        except Exception as e:
            print(f"  Error processing row {index}: {e}")
            continue

    print(f"  Extracted {count} images to {output_dir}")

def main():
    for name, config in DATASETS_CONFIG.items():
        process_dataset(name, config)

if __name__ == "__main__":
    main()
