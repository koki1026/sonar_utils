#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import io
from sonarlight import Sonar

# Add module path
import sys
sys.path.append(str(Path(__file__).parent))

def parse_time_str(t_str):
    # "M:SS" or "H:MM:SS" -> seconds
    parts = list(map(int, t_str.split(':')))
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0.0

def crop_sonar_image(full_img, y_start, y_stop, side, crop_size=1280):
    h, w = full_img.shape
    
    # Mode handling (left/right) - assuming standard sonarlight/make_image_data logic
    if side == 'left':
        x_start = 0
    else: # right
        x_start = max(w - crop_size, 0)
        
    # Y-centering logic (similar to make_image_data but simpler/deterministic)
    # y_start, y_stop from csv are the target ROI. 
    # We want to capture this ROI. 
    # make_image_data uses random jitter. We'll center the ROI in the crop if possible.
    roi_center = (y_start + y_stop) // 2
    crop_y_start = roi_center - crop_size // 2
    
    # Clip
    crop_y_start = max(0, min(crop_y_start, h - crop_size))
    
    crop = full_img[crop_y_start : crop_y_start + crop_size, x_start : x_start + crop_size]
    # Flip UD if side is right? make_image_data does flipud.
    # "crop_flipud = np.flipud(sidescan_cropped)"
    # We will follow that.
    crop = np.flipud(crop)
    
    return crop

def create_layout_1(img_pil, params):
    # 1. Image + Overlay Text (Top Left)
    draw = ImageDraw.Draw(img_pil)
    text = f"Pos: ({params['x']:.2f}, {params['y']:.2f})\nVel: ({params['vx']:.2f}, {params['vy']:.2f})\nAcc: ({params['ax']:.2f}, {params['ay']:.2f})"
    draw.text((10, 10), text, fill="white")
    return img_pil

def create_layout_2(img_pil, params):
    # 2. Image + Overlay Text (Bottom Right)
    draw = ImageDraw.Draw(img_pil)
    text = f"X:{params['x']:.1f} Y:{params['y']:.1f}\nV:{params['v_mag']:.1f} A:{params['a_mag']:.1f}"
    # Calculate text size (approx)
    w, h = img_pil.size
    draw.text((w - 150, h - 50), text, fill="yellow")
    return img_pil

def create_layout_3(img_pil, params):
    # 3. Side-by-Side: Image | Parameter Text Block
    dst = Image.new('RGB', (img_pil.width + 300, img_pil.height), (0, 0, 0))
    dst.paste(img_pil, (0, 0))
    draw = ImageDraw.Draw(dst)
    text = f"CONTROL PARAMETERS\n\nPosition:\n X: {params['x']:.3f} m\n Y: {params['y']:.3f} m\n\nVelocity:\n Vx: {params['vx']:.3f} m/s\n Vy: {params['vy']:.3f} m/s\n Mag: {params['v_mag']:.3f}\n\nAcceleration:\n Ax: {params['ax']:.3f}\n Ay: {params['ay']:.3f}"
    draw.text((img_pil.width + 20, 50), text, fill="white")
    return dst

def create_layout_4(img_pil, params, lidar_history):
    # 4. Image + Trajectory Plot (Side by Side)
    # Generate plot
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(lidar_history['smooth_x'], lidar_history['smooth_y'], 'b-', alpha=0.5)
    ax.plot(params['x'], params['y'], 'ro', label='Current')
    ax.set_title("Trajectory")
    ax.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close()
    buf.seek(0)
    plot_img = Image.open(buf)
    
    dst = Image.new('RGB', (img_pil.width + plot_img.width, max(img_pil.height, plot_img.height)), (0,0,0))
    dst.paste(img_pil, (0, 0))
    dst.paste(plot_img, (img_pil.width, 0))
    return dst

def create_layout_5(img_pil, params, lidar_history):
    # 5. Image + Velocity Plot
    fig, ax = plt.subplots(figsize=(4, 4))
    t = lidar_history['time'] - lidar_history['time'].iloc[0]
    v = np.hypot(lidar_history['vx'], lidar_history['vy'])
    ax.plot(t, v, 'g-')
    # Mark current time ?? (We don't know current t relative easily easily here without passing it)
    # Just plot whole history for context
    ax.set_title("Speed Profile")
    ax.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close()
    buf.seek(0)
    plot_img = Image.open(buf)
    
    dst = Image.new('RGB', (img_pil.width + plot_img.width, max(img_pil.height, plot_img.height)), (0,0,0))
    dst.paste(img_pil, (0, 0))
    dst.paste(plot_img, (img_pil.width, 0))
    return dst

def create_layout_6(img_pil, params):
    # 6. Bottom Text
    dst = Image.new('RGB', (img_pil.width, img_pil.height + 100), (0, 0, 0))
    dst.paste(img_pil, (0, 0))
    draw = ImageDraw.Draw(dst)
    text = f"X: {params['x']:.2f}  Y: {params['y']:.2f}  V_mag: {params['v_mag']:.2f}  A_mag: {params['a_mag']:.2f}"
    draw.text((20, img_pil.height + 40), text, fill="white")
    return dst

def create_layout_7(img_pil, params, lidar_history):
    # 7. Bottom Plot (Acceleration)
    fig, ax = plt.subplots(figsize=(6, 2))
    t = lidar_history['time'] - lidar_history['time'].iloc[0]
    a = np.hypot(lidar_history['ax'], lidar_history['ay'])
    ax.plot(t, a, 'm-')
    ax.set_title("Acceleration Magnitude")
    ax.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close()
    buf.seek(0)
    plot_img = Image.open(buf)
    # Resize plot width to match image check??
    # Assuming image is 1280 wide, plot is 600px wide. Center it.
    
    dst = Image.new('RGB', (img_pil.width, img_pil.height + plot_img.height), (255, 255, 255))
    dst.paste(img_pil, (0, 0))
    dst.paste(plot_img, ((img_pil.width - plot_img.width)//2, img_pil.height))
    return dst

def create_layout_8(img_pil, params):
    # 8. Clean Image (Data in separate CSV only - this function just returns image)
    # We might add a small scale bar or ID
    draw = ImageDraw.Draw(img_pil)
    draw.text((10, 10), "RAW DATA ONLY", fill="red")
    return img_pil

def create_layout_9(img_pil, params):
    # 9. Corner Box with Opacity
    # Create translucent box
    overlay = Image.new('RGBA', img_pil.size, (0,0,0,0))
    draw = ImageDraw.Draw(overlay)
    box_w, box_h = 300, 150
    draw.rectangle((0, 0, box_w, box_h), fill=(0, 0, 0, 128))
    
    text = f"Lat: {params['x']:.2f}\nLon: {params['y']:.2f}\nSpd: {params['v_mag']:.2f}"
    draw.text((10, 10), text, fill="white")
    
    img_pil = img_pil.convert('RGBA')
    return Image.alpha_composite(img_pil, overlay).convert('RGB')

def create_layout_10(img_pil, params, lidar_history):
    # 10. Dashboard (Side panel with multiple plots)
    # Plt 1: Trajectory
    # Plt 2: Speed
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3, 6))
    
    ax1.plot(lidar_history['smooth_x'], lidar_history['smooth_y'], 'b-')
    ax1.plot(params['x'], params['y'], 'ro')
    ax1.set_title("XY")
    
    t = lidar_history['time'] - lidar_history['time'].iloc[0]
    v = np.hypot(lidar_history['vx'], lidar_history['vy'])
    ax2.plot(t, v, 'g-')
    ax2.set_title("Speed")
    
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close()
    buf.seek(0)
    plot_img = Image.open(buf)

    dst = Image.new('RGB', (img_pil.width + plot_img.width, max(img_pil.height, plot_img.height)), (50, 50, 50))
    dst.paste(img_pil, (0, 0))
    dst.paste(plot_img, (img_pil.width, 0))
    return dst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar_csv", required=True)
    parser.add_argument("--sl3", required=True)
    parser.add_argument("--y1_csv", required=True)
    parser.add_argument("--time_y1_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--offset", type=float, default=14.5, help="Lidar = Sonar - Offset")
    args = parser.parse_args()
    
    # Load Data
    lidar_df = pd.read_csv(args.lidar_csv)
    y1_df = pd.read_csv(args.y1_csv) # id, y_start, y_stop, side
    time_df = pd.read_csv(args.time_y1_csv) # start_time, stop_time, side
    
    # Lidar Start Time (Epoch)
    lidar_t0 = lidar_df['time'].iloc[0]

    # Load Sonar Image (This might be slow, optimize by loading once)
    print("Loading SL3...")
    sl3 = Sonar(args.sl3)
    full_img = sl3.image("sidescan")
    
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Metadata list
    metadata = []
    
    print("Generating dataset...")
    for idx, row in y1_df.iterrows():
        if idx >= len(time_df):
            break
            
        t_row = time_df.iloc[idx]
        
        # Parse times
        sonar_start_s = parse_time_str(t_row['start_time'])
        sonar_stop_s = parse_time_str(t_row['stop_time'])
        sonar_mid_s = (sonar_start_s + sonar_stop_s) / 2.0
        
        # Map to Lidar Time (Epoch)
        # Lidar_Rel = Sonar_Rel - Offset
        # Lidar_Abs = Lidar_Start_Epoch + Lidar_Rel
        lidar_target_rel = sonar_mid_s - args.offset
        lidar_target_abs = lidar_t0 + lidar_target_rel
        
        # Find closest Lidar row
        # calc delta
        deltas = (lidar_df['time'] - lidar_target_abs).abs()
        min_idx = deltas.argmin()
        
        if deltas.iloc[min_idx] > 2.0: # If drift > 2s, maybe out of range
            print(f"Sample {idx+1}: Time match drift {deltas.iloc[min_idx]:.2f}s, skipping.")
            continue
            
        lidar_row = lidar_df.iloc[min_idx]
        
        params = {
            'id': int(row['id']),
            'x': lidar_row['smooth_x'],
            'y': lidar_row['smooth_y'],
            'vx': lidar_row['vx'],
            'vy': lidar_row['vy'],
            'ax': lidar_row['ax'],
            'ay': lidar_row['ay'],
            'v_mag': np.hypot(lidar_row['vx'], lidar_row['vy']),
            'a_mag': np.hypot(lidar_row['ax'], lidar_row['ay']),
        }
        
        metadata.append(params)
        
        # Crop Image
        crop = crop_sonar_image(full_img, row['y_start'], row['y_stop'], row['side'])
        # Normalize crop to image
        crop_u8 = (255 * (crop - crop.min()) / (crop.max() - crop.min())).astype(np.uint8)
        img_pil = Image.fromarray(crop_u8)
        
        # Generate Variations
        layout_id = (idx % 10) + 1
        
        if layout_id == 1:
            res = create_layout_1(img_pil.copy(), params)
        elif layout_id == 2:
            res = create_layout_2(img_pil.copy(), params)
        elif layout_id == 3:
            res = create_layout_3(img_pil.copy(), params)
        elif layout_id == 4:
            res = create_layout_4(img_pil.copy(), params, lidar_df)
        elif layout_id == 5:
            res = create_layout_5(img_pil.copy(), params, lidar_df)
        elif layout_id == 6:
            res = create_layout_6(img_pil.copy(), params)
        elif layout_id == 7:
            res = create_layout_7(img_pil.copy(), params, lidar_df)
        elif layout_id == 8:
            res = create_layout_8(img_pil.copy(), params)
        elif layout_id == 9:
            res = create_layout_9(img_pil.copy(), params)
        elif layout_id == 10:
            res = create_layout_10(img_pil.copy(), params, lidar_df)
        else:
            res = create_layout_1(img_pil.copy(), params)

        # Save Image
        s_name = f"sample_{params['id']:03d}_layout_{layout_id}.png"
        res.save(out_path / s_name)
        
    # Save Metadata CSV
    pd.DataFrame(metadata).to_csv(out_path / "dataset_metadata.csv", index=False)
    print("Done.")

if __name__ == "__main__":
    main()
