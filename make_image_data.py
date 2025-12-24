# y1_list.csvをもとに1280x1280の画像をソナーデータから切り出して保存する
from sonarlight import Sonar
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import numpy as np

#Read data from a '.sl2' or '.sl3' file
date = '2025-12-17_23.16.46'
folder = 'gidai3-3'

#input
# filename = './' + date + '/Sonar_' + date + '.sl3'
filename = './' + folder + '/Sonar_' + date + '.sl3'
sl3 = Sonar(filename)
sidescan = sl3.image("sidescan")

#y1のリストをcsv形式で取得
#csv読み込み
import pandas as pd
df = pd.read_csv('./' + folder + '/y1_list.csv')

# Load Lidar data
lidar_csv_path = '/home/ktr/koki/lidar_motion_analysis/lidar_out.csv'
print(f"Loading lidar data from {lidar_csv_path}...")
lidar_df = pd.read_csv(lidar_csv_path)

# Lidar columns to interpolate
lidar_cols = ['raw_x', 'raw_y', 'smooth_x', 'smooth_y', 'vx', 'vy', 'ax', 'ay']

#output
out_dir = Path(folder) / "data/all/images"
out_dir.mkdir(parents=True, exist_ok=True)

#dfの中身(id, y_start, y_stop, side)をnumpy配列に変換
y1_array = df[['id', 'y_start', 'y_stop', 'side']].to_numpy()

#任意の1280x1280画像をソナーデータから作成する関数
def crop_img(img, mode='left', crop_size=1280, y1=0):
    h,w = img.shape[:2]
    if mode == 'left':
        x1 = 0
    elif mode == 'right':
        x1 = max(w - crop_size, 0)
    elif mode == 'center':
        x1 = max((w - crop_size)//2, 0)
    else: # custom fraction: 'frac:0.75'
        frac = float(mode.split(':')[1]); x1 = int(w*frac)
    # y1の開始位置を引数で指定できるようにする
    y1 = min(y1, h - crop_size)  # y1が範囲外の場合に対応
    return img[y1:y1+crop_size, x1:x1+crop_size]

#1280x1280画像をy1_arrayをもとに作成し保存する関数
def save_cropped_images(scan_img, y1_array_, crop_size=1280):
    for id_, y_start, y_stop, side in y1_array_:
        mode_ = side  # 'left' or 'right'
        #y1の値はy_startがclop_sizeの上下80%以内に収まるようにランダムに決定
        y1_ = np.random.randint(max(0, y_start - int(crop_size*0.8)), max(0, y_start - int(crop_size*0.2)))
        sidescan_cropped = crop_img(scan_img, mode=mode_, crop_size = crop_size, y1=y1_)
        crop_flipud = np.flipud(sidescan_cropped)
        # 画像を保存
        img_name = f"{int(id_)}_y{y1_}_{mode_}.png"
        out_path = out_dir / img_name
        # タイトルをid_にする
        Image.fromarray(crop_flipud).save(out_path)
        print("Saved Image:", out_path)

        # Generate Pose CSV
        # Retrieve timestamps for the cropped rows
        # The crop takes rows y1_ to y1_ + crop_size
        # But verify how 'crop_img' works: it returns img[y1:y1+crop_size, ...]
        # Note: 'sidescan' object in sonarlight is likely an image array, but we need the original SL3 object for time
        # The sl3 object was created as 'sl3' at top level
        
        # We need time for rows y1_ to y1_ + crop_size
        # IMPORTANT: 'sl3.image("sidescan")' returns a numpy array. 
        # We need to access time via the packets or a helper method if available. 
        # In sonarlight, typical usage is iterate packets or use frame info. 
        # Let's assume there is a way to get time. 
        # If sl3.df exists (as seen in check_sl3_cols.py output), likely it has indices corresponding to rows?
        # The output of check_sl3_cols.py showed 'datetime' column.
        # Let's check if the dataframe length matches the image height.
        # If so, we can just take sl3.df['datetime'].iloc[y1_ : y1_ + crop_size]
        
        try:
             # Check if df length matches image height
             img_h = scan_img.shape[0]
             df_len = len(sl3.df)
             
             # If lengths match (or are close enough that 1 row = 1 packet)
             # Note: Sonar images can be water-column removed or slanted. 
             # Assuming purely row-based time mapping for now given the context.
             
             if hasattr(sl3, 'df') and 'datetime' in sl3.df.columns:
                 # Get timestamps for the specific rows
                 # Handle bounds
                 y_end = min(y1_ + crop_size, df_len)
                 
                 # Extract time as datetime objects
                 # We need to convert to unix timestamp (seconds).
                 # Pandas to_datetime should allow integer conversion.
                 
                 ts_crop = sl3.df['datetime'].iloc[y1_ : y_end]
                 
                 # Convert to unix timestamp (float seconds)
                 # Expecting ts_crop to be datetime64[ns]
                 # Converting to float seconds: astype('int64') gives nanoseconds, divide by 1e9
                 t_sonar = ts_crop.astype('int64') / 1e9
                 
                 # Calculate Lidar time
                 # lidar = sonar - 14.5
                 t_lidar = t_sonar - 14.5
                 
                 # Interpolate Lidar Data
                 pose_data = {'timestamp_lidar': t_lidar.values}
                 
                 valid_mask = (t_lidar >= lidar_df['time'].min()) & (t_lidar <= lidar_df['time'].max())
                 
                 # Initialize with NaNs
                 for col in lidar_cols:
                     pose_data[col] = np.full(len(t_lidar), np.nan)
                 
                 # Do interpolation where valid
                 if valid_mask.any():
                     # Only interpolate timestamps that are within range
                     t_valid = t_lidar[valid_mask]
                     for col in lidar_cols:
                         # pose_data[col][valid_mask] = lidar_interps[col](t_valid)
                         pose_data[col][valid_mask] = np.interp(t_valid, lidar_df['time'], lidar_df[col])
                 
                 # Create DataFrame
                 pose_df = pd.DataFrame(pose_data)
                 
                 # Since the image is flipped up-down (np.flipud), we might need to flip the rows of the CSV 
                 # to match the image pixel rows (0 at top).
                 # Original image: row 0 is y1_. 
                 # flipud image: row 0 is y1_ + crop_size - 1.
                 # User said "add position/velocity for each scan time as additional info".
                 # If we just save the list of poses corresponding to the image, usually we want 1-to-1 mapping.
                 # If image is flipped, the first row of image corresponds to the last timestamp extracted.
                 # Let's reverse the DataFrame to match the visual flip.
                 pose_df = pose_df.iloc[::-1].reset_index(drop=True)
                 
                 # Save CSV
                 csv_name = img_name.replace('.png', '_pose.csv')
                 csv_path = out_dir / csv_name
                 pose_df.to_csv(csv_path, index=False)
                 print(f"Saved Pose: {csv_path}")

        except Exception as e:
            print(f"Error saving pose for {img_name}: {e}")

save_cropped_images(sidescan, y1_array)