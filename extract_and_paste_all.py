import pandas as pd
import numpy as np
from sonarlight import Sonar
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import random
import os

# === 設定パラメータ (Multi-Dataset Configuration) ===

DATASETS = [
    # (Folder Name, Timestamp/SL3 Parent Folder, Side)
    # ("gidai3-1", "2025-12-17_22.12.15", "left"),   # Done
    # ("gidai3-1", "2025-12-17_22.12.15", "right"),  # Done
    # ("gidai3-2", "2025-12-17_22.52.22", "left"),
    # ("gidai3-2", "2025-12-17_22.52.22", "right"),
    # ("gidai3-3", "2025-12-17_23.16.46", "left"),
    # ("gidai3-3", "2025-12-17_23.16.46", "right"),
    # ("gidai3-4", "2025-12-17_23.43.25", "left"),
    ("gidai3-4", "2025-12-17_23.43.25", "right"), # Now processing
]

# 共通: Lidar Data Path (Assuming one big file or same structure?)
# User's previous code used a hardcoded Lidar CSV.
# If Lidar timestamps cover all these sessions, we can reuse it.
LIDAR_CSV_PATH = Path("/home/koki22/make_data/sonar_utils/lidar_motion_analysis/lidar_out.csv")

# 出力画像のサイズ (背景画像のサイズ)
OUTPUT_SIZE = (1280, 1280)  # (Width, Height)

# 切り出す際の左右の幅
TARGET_CROP_WIDTH = 1280

# チャンクサイズ (高さ)
CHUNK_HEIGHT = 1280


def load_background(bg_dir, size):
    """
    背景画像を読み込む。なければ生成する。
    """
    if bg_dir.exists():
        bg_files = list(bg_dir.glob("*.png"))
        if bg_files:
            bg_path = random.choice(bg_files)
            try:
                bg = Image.open(bg_path).convert("L") # グレースケールと仮定
                bg = bg.resize(size)
                return np.array(bg)
            except Exception as e:
                print(f"Error loading background {bg_path}: {e}")
    
    # フォールバック: 黒画像 (またはノイズ)
    return np.zeros((size[1], size[0]), dtype=np.uint8)

def crop_strip(img, y_start, y_stop, side, crop_width=1280):
    """
    指定されたY範囲とSideで画像を切り出す(ストリップ画像)。
    """
    h, w = img.shape[:2]
    
    # Y座標のクリップと調整
    y_start = max(0, y_start)
    y_stop = min(h, y_stop)
    
    if y_start > y_stop:
        y_start, y_stop = y_stop, y_start
        
    if y_start == y_stop:
        y_stop += 1
        
    if y_start >= h or y_stop <= 0:
        return None

    # X座標の決定
    if side == 'left':
        x1 = 0
        x2 = min(w, crop_width)
    elif side == 'right':
        x1 = max(0, w - crop_width)
        x2 = w
    else:
        x1 = 0
        x2 = min(w, crop_width)
        
    strip = img[y_start:y_stop, x1:x2]
    return strip

def process_dataset(folder_name, date_timestamp, target_side='right'):
    print(f"\n=== Processing Dataset: {folder_name} ({date_timestamp}) [Side: {target_side}] ===")
    
    sl3_filename = f'/home/koki22/make_data/pool/{date_timestamp}/Sonar_{date_timestamp}.sl3'
    if not os.path.exists(sl3_filename):
        print(f"SL3 File NOT found: {sl3_filename}")
        print("Skipping...")
        return

    out_dir = Path(f"/home/koki22/make_data/sonar_utils/{folder_name}/data/pasted_images_{target_side}")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    bg_dir = Path(f"/home/koki22/make_data/sonar_utils/{folder_name}/data/train&val_data/empty")

    print(f"Loading Sonar data: {sl3_filename}")
    try:
        sl3 = Sonar(sl3_filename)
        sidescan = sl3.image("sidescan")
    except Exception as e:
        print(f"Error loading SL3 file: {e}")
        return
    
    total_scans = sidescan.shape[0]
    print(f"Total scans: {total_scans}")

    print(f"Loading Lidar data: {LIDAR_CSV_PATH}")
    try:
        lidar_df = pd.read_csv(LIDAR_CSV_PATH)
    except Exception as e:
        print(f"Error loading Lidar CSV: {e}")
        return
    
    # Data columns to interpolate
    lidar_cols = ['raw_y', 'smooth_y', 'vy', 'ay']
    
    count = 0
    
    for y_start in range(0, total_scans, CHUNK_HEIGHT):
        y_stop = min(y_start + CHUNK_HEIGHT, total_scans)
        
        # 切り出し (ストリップ)
        strip = crop_strip(sidescan, y_start, y_stop, target_side, crop_width=TARGET_CROP_WIDTH)
        
        if strip is None or strip.size == 0:
            continue

        # --- Lidar Sync & Crop ---
        h_sonar_df = len(sl3.df)
        h_image = sidescan.shape[0]
        ratio = h_sonar_df / h_image
        
        df_y_start = int(y_start * ratio)
        df_y_stop = int(y_stop * ratio)
        valid_y_start = max(0, df_y_start)
        valid_y_stop = min(h_sonar_df, df_y_stop)
        
        if valid_y_start > valid_y_stop:
             valid_y_start, valid_y_stop = valid_y_stop, valid_y_start
             
        # Timestamp抽出
        sonar_ts_slice = sl3.df['datetime'].iloc[valid_y_start:valid_y_stop]
        sonar_ts_unix = sonar_ts_slice.astype('int64') / 1e9
        target_lidar_ts = sonar_ts_unix - 0.0
        
        lidar_source_time = lidar_df['time'].values
        
        cropped_lidar_data = {}
        cropped_lidar_data['timestamp_lidar'] = target_lidar_ts.values
        
        for col in lidar_cols:
            if col in lidar_df.columns:
                interp_val = np.interp(target_lidar_ts.values, lidar_source_time, lidar_df[col].values, left=np.nan, right=np.nan)
                cropped_lidar_data[col] = interp_val
            else:
                cropped_lidar_data[col] = np.full_like(target_lidar_ts.values, np.nan)
                
        cropped_lidar_df = pd.DataFrame(cropped_lidar_data)
        
        # --- Transform (Flip) ---
        strip = np.flipud(strip)
        cropped_lidar_df = cropped_lidar_df.iloc[::-1].reset_index(drop=True)
        
        # 背景準備
        bg = load_background(bg_dir, OUTPUT_SIZE)
        bg_h, bg_w = bg.shape[:2]
        strip_h, strip_w = strip.shape[:2]
        
        # --- Transform (Resize) ---
        scale = OUTPUT_SIZE[0] / strip_w
        new_w = OUTPUT_SIZE[0]
        new_h = max(1, int(strip_h * scale))
        
        strip_pil = Image.fromarray(strip)
        strip_resized = strip_pil.resize((new_w, new_h), Image.LANCZOS)
        strip_arr = np.array(strip_resized)
        
        # Pose Resample
        orig_len = len(cropped_lidar_df)
        if orig_len > 1 and new_h > 0:
            x_old = np.linspace(0, orig_len - 1, orig_len)
            x_new = np.linspace(0, orig_len - 1, new_h)
            resized_lidar_data = {}
            for col in cropped_lidar_df.columns:
                vals = cropped_lidar_df[col].values
                resized_vals = np.interp(x_new, x_old, vals)
                resized_lidar_data[col] = resized_vals
            resized_lidar_df = pd.DataFrame(resized_lidar_data)
        else:
            resized_lidar_df = pd.DataFrame(np.nan, index=range(new_h), columns=cropped_lidar_df.columns)

        # --- Paste ---
        paste_y = 0
        out_img_arr = bg.copy()
        try:
            h_paste = min(new_h, bg_h - paste_y)
            out_img_arr[paste_y:paste_y+h_paste, 0:new_w] = strip_arr[:h_paste, :new_w]
        except ValueError as e:
            print(f"Error pasting chunk y={y_start}: {e}")
            continue

        # --- Canvas Expansion & Text Drawing ---
        FINAL_W, FINAL_H = 2560, 1280
        final_canvas = Image.new("L", (FINAL_W, FINAL_H), color=0)
        final_canvas.paste(Image.fromarray(out_img_arr), (0, 0))
        draw = ImageDraw.Draw(final_canvas)
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
        except:
            font = ImageFont.load_default()
            
        scan_height = y_stop - y_start
        if scan_height > 0:
            px_per_scan = new_h / scan_height
            for s in range(y_start, y_stop + 1):
                rel_s = s - y_start
                pixel_y = new_h - (rel_s * px_per_scan)
                if 0 <= pixel_y < FINAL_H:
                    draw_y = int(pixel_y)
                    if s % 10 == 0:
                        draw.line([(1280, draw_y), (1300, draw_y)], fill=255, width=2)
                        draw.text((1310, draw_y - 12), f"{s}", fill=255, font=font)
                    else:
                        draw.line([(1280, draw_y), (1290, draw_y)], fill=255, width=1)
        else:
             draw.text((1300, 100), "No Data", fill=100, font=font)

        # Pose貼り付け
        final_pose_df = pd.DataFrame(np.nan, index=range(OUTPUT_SIZE[1]), columns=resized_lidar_df.columns)
        end_idx = paste_y + h_paste
        if h_paste > 0:
            final_pose_df.iloc[paste_y:end_idx, :] = resized_lidar_df.iloc[:h_paste, :].values

        out_path_img = out_dir / f"all_y{y_start}_{target_side}.png"
        final_canvas.save(out_path_img)
        
        out_path_csv = out_dir / f"all_y{y_start}_{target_side}_pose.csv"
        final_pose_df.to_csv(out_path_csv, index=False)
        
        if count % 10 == 0:
            print(f"[{folder_name}] Processed chunk {count}: y={y_start}")
        
        count += 1
    print(f"[{folder_name}] Done. Processed {count} chunks.")

def main():
    for folder, timestamp, side in DATASETS:
        process_dataset(folder, timestamp, side)

if __name__ == "__main__":
    main()
