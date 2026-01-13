import os
import cv2
import numpy as np
import pandas as pd
import random
from pathlib import Path
import glob

# --- Configuration ---
BASE_POOL_DIR = Path("/home/koki22/make_data/pool")
DATASET_PREP_DIR = Path("/home/koki22/make_data/dataset_prep")
MASTER_BG_LIST = DATASET_PREP_DIR / "master_background_list.csv"
OUTPUT_IMAGES_DIR = DATASET_PREP_DIR / "data/images"
OUTPUT_LABELS_DIR = DATASET_PREP_DIR / "data/labels"

# Canvas Settings
PATCH_SIZE = 1280
BG_SRC_WIDTH = 2560

# Mapping Source ID to Folder Name
SOURCE_MAP = {
    1: "gidai3-1",
    2: "gidai3-2",
    3: "gidai3-3",
    4: "gidai3-4"
}

def get_image_chunk(img_dir, target_y, canvas_height=1280):
    """
    Finds the image chunk that contains the target_y.
    Scan Y logic: scan = y_start + (1280 - pixelY)
    So pixelY = 1280 - (scan - y_start)
    Image covers scan range [y_start, y_start + 1280]
    """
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
    
    # We want the chunk that covers the target_y
    for y_start, f_path in chunks:
        if y_start <= target_y <= y_start + canvas_height:
             return y_start, f_path
            
    return None, None

def load_targets():
    """
    Loads all target images from cropped_targets folders.
    Returns a list of (image_data, info_dict)
    """
    targets = []
    print("Loading targets...")
    for src_id, folder_name in SOURCE_MAP.items():
        target_dir = BASE_POOL_DIR / folder_name / "data/cropped_targets"
        if not target_dir.exists():
            continue
            
        pngs = list(target_dir.glob("*.png"))
        print(f"  Found {len(pngs)} targets in {folder_name}")
        
        for p in pngs:
            img = cv2.imread(str(p))
            if img is not None:
                targets.append(img)
    
    print(f"Total targets loaded: {len(targets)}")
    return targets

def create_background_stream(bg_df):
    """
    Creates a list of background strips (images).
    """
    print("Generating background strips...")
    strips = []
    
    # Randomize order
    bg_df = bg_df.sample(frac=1).reset_index(drop=True)
    
    for index, row in bg_df.iterrows():
        src_id = row['dataset_source']
        y_start_scan = row['y_start']
        y_stop_scan = row['y_stop']
        
        # Determine actual top/bottom in scan coordinates
        # y_start is usually > y_stop in the logic? 
        # Let's check the CSV. 
        # CSV example: y_start=3165, y_stop=3444. 
        # Wait, if y_start < y_stop, then y_stop is "higher" in scan number?
        # App.js: pStart = H - (row.y_start - imgYStart).
        # Pixel Y 0 is Scan Max. Pixel Y H is Scan Min.
        # So higher scan number = smaller pixel Y (Top of image).
        # In CSV, typically we selected Top then Bottom using mouse.
        # If I clicked top then bottom, Top Y (Pixel) < Bottom Y (Pixel).
        # Top Scan > Bottom Scan.
        # But looking at CSV: 1,1,right,3165,3444.
        # If 3444 is "Top", then 3444 > 3165.
        # Let's assume Scan coordinates.
        # Max Scan = Top of feature? 
        
        min_scan = min(y_start_scan, y_stop_scan)
        max_scan = max(y_start_scan, y_stop_scan)
        
        folder_name = SOURCE_MAP.get(src_id)
        if not folder_name: continue
        
        img_dir = BASE_POOL_DIR / folder_name / "data/pasted_images_right"
        
        # We might span multiple chunks if range is large, but usually backgrounds are small?
        # Check CSV again. |3444 - 3165| = 279. 
        # It should fit in one chunk mostly.
        # If it spans, we just pick the chunk containing the midpoint for simplicity or just the start.
        
        mid_scan = (min_scan + max_scan) / 2
        chunk_start, chunk_path = get_image_chunk(img_dir, mid_scan)
        
        if not chunk_path: 
            # Try lower bound
            chunk_start, chunk_path = get_image_chunk(img_dir, min_scan)
            if not chunk_path: continue

        img = cv2.imread(str(chunk_path))
        if img is None: continue
        
        # Convert Scan to Pixel
        # pixel = 1280 - (scan - chunk_start)
        # Top Pixel (from Max Scan)
        p_top = 1280 - (max_scan - chunk_start)
        # Bottom Pixel (from Min Scan)
        p_bottom = 1280 - (min_scan - chunk_start)
        
        # Clamp
        p_top = max(0, min(1280, int(p_top)))
        p_bottom = max(0, min(1280, int(p_bottom)))
        
        if p_top >= p_bottom:
            # Maybe inverted logic or same line
            # If p_top == p_bottom, skip
            continue
            
        strip = img[p_top:p_bottom, :] # Keep full width (2560)
        
        if strip.shape[0] > 10: # Min height filtering
            strips.append(strip)
            
    print(f"Generated {len(strips)} background strips.")
    return strips

def generate_dataset():
    # Setup Output
    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load Data
    bg_df = pd.read_csv(MASTER_BG_LIST)
    targets = load_targets()
    bg_strips = create_background_stream(bg_df)
    
    if not targets:
        print("No targets found. Exiting.")
        return
    if not bg_strips:
        print("No background strips found. Exiting.")
        return

    # Total height of all strips
    total_bg_height = sum(s.shape[0] for s in bg_strips)
    print(f"Total available background height: {total_bg_height} px")
    
    # We want to create one image per target? 
    # Or shuffle targets and place them on the long background.
    # The requirement: "ランダムに並べ替えてから上から順に切り出していきます" (Shuffle lists, then crop sequentially from the top).
    # Then paste targets.
    
    # Strategy:
    # 1. Concatenate all shuffled strips into one HUGE vertical image (or virtual list).
    #    Since it might be too large for memory if we just concat, let's keep list and index.
    # 2. Iterate N times (where N = number of targets).
    # 3. For each iteration, extract a 1280x1280 patch from the "stream".
    #    We need output 1280x1280.
    #    If we just concat strips, we get Width=2560.
    #    So we extract 1280x1280 from (Random X, Current Y).
    #    "Current Y" moves down? "上から順に切り出して" (Crop from top in order).
    #    So we move Y sliding window.
    
    current_strip_idx = 0
    current_y_in_strip = 0
    
    generated_count = 0
    
    random.shuffle(targets)
    
    for i, target_img in enumerate(targets):
        # 1. Create a 1280x1280 background patch
        # We need to assemble 1280 lines from the strips starting at current position
        
        patch_lines = []
        lines_needed = PATCH_SIZE
        
        while lines_needed > 0:
            if current_strip_idx >= len(bg_strips):
                # Loop back to start if we run out of background
                current_strip_idx = 0
                current_y_in_strip = 0
                random.shuffle(bg_strips) # Reshuffle for variety
            
            strip = bg_strips[current_strip_idx]
            remaining_in_strip = strip.shape[0] - current_y_in_strip
            
            take = min(lines_needed, remaining_in_strip)
            
            chunk = strip[current_y_in_strip : current_y_in_strip + take, :]
            patch_lines.append(chunk)
            
            lines_needed -= take
            current_y_in_strip += take
            
            if current_y_in_strip >= strip.shape[0]:
                current_strip_idx += 1
                current_y_in_strip = 0
        
        full_bg_slice = np.vstack(patch_lines) # shape (1280, 2560, 3)
        
        # Random Crop in X
        # Width is 2560. We need 1280.
        max_x = BG_SRC_WIDTH - PATCH_SIZE
        start_x = random.randint(0, max_x)
        
        bg_patch = full_bg_slice[:, start_x : start_x + PATCH_SIZE]
        
        # 2. Paste Target
        t_h, t_w = target_img.shape[:2]
        
        if t_h > PATCH_SIZE or t_w > PATCH_SIZE:
             # Resize target if too big? Or skip?
             # Let's skip for now or resize.
             if t_h > PATCH_SIZE:
                 scale = PATCH_SIZE / t_h
                 target_img = cv2.resize(target_img, (0,0), fx=scale, fy=scale)
             if t_w > PATCH_SIZE:
                 scale = PATCH_SIZE / t_w
                 target_img = cv2.resize(target_img, (0,0), fx=scale, fy=scale)
             t_h, t_w = target_img.shape[:2]
        
        # Random position
        max_paste_y = PATCH_SIZE - t_h
        max_paste_x = PATCH_SIZE - t_w
        
        paste_y = random.randint(0, max_paste_y)
        paste_x = random.randint(0, max_paste_x)
        
        # Create final image
        final_img = bg_patch.copy()
        
        # Naive paste (overwrite)
        # Verify region
        final_img[paste_y : paste_y + t_h, paste_x : paste_x + t_w] = target_img
        
        # 3. Save Image
        filename = f"synthetic_{i:04d}"
        img_path = OUTPUT_IMAGES_DIR / f"{filename}.png"
        cv2.imwrite(str(img_path), final_img)
        
        # 4. Save Label (YOLO)
        # Class 0, center_x, center_y, w, h (Normalized)
        
        center_x = (paste_x + t_w / 2) / PATCH_SIZE
        center_y = (paste_y + t_h / 2) / PATCH_SIZE
        norm_w = t_w / PATCH_SIZE
        norm_h = t_h / PATCH_SIZE
        
        label_path = OUTPUT_LABELS_DIR / f"{filename}.txt"
        with open(label_path, "w") as f:
            f.write(f"0 {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}\n")
            
        generated_count += 1
        
    print(f"Successfully generated {generated_count} images and labels in {DATASET_PREP_DIR}")

if __name__ == "__main__":
    generate_dataset()
