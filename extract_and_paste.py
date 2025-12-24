import pandas as pd
import numpy as np
from sonarlight import Sonar
from PIL import Image
from pathlib import Path
import random
import os

# === 設定パラメータ ===
DATE = '2025-12-17_23.16.46'
FOLDER = 'gidai3-3'
SL3_FILENAME = f'./{FOLDER}/Sonar_{DATE}.sl3'
CSV_FILENAME = f'./{FOLDER}/y1_list.csv'

# 出力先
OUT_DIR = Path(FOLDER) / "data/pasted_images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 背景画像ディレクトリ (もしあれば)
# なければ黒画像やノイズを生成して代用
BG_DIR = Path(FOLDER) / "data/train&val_data/empty" 

# 出力画像のサイズ (背景画像のサイズ)
OUTPUT_SIZE = (1280, 1280)  # (Width, Height)

# 切り出す際の左右の幅 (make_image_data.py では 1280 だが、出力が 640 なので調整が必要か？)
# ここでは「指定されたSideの端から一定幅」を切り出すことにする
#TARGET_CROP_WIDTH = 1280 # とりあえず元の解像度を維持して広く取る
TARGET_CROP_WIDTH = 1280 #!!!!!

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
    # print("No background found, creating empty black image.")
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
        # 範囲が0の場合は最低1ピクセル確保、あるいはユーザーの意図によりスキップするかだが、
        # ここでは「その位置」として1px確保してみる
        y_stop += 1
        
    if y_start >= h or y_stop <= 0:
        return None

    # X座標の決定 (make_image_data.py のロジック準拠)
    if side == 'left':
        x1 = 0
        x2 = min(w, crop_width)
    elif side == 'right':
        x1 = max(0, w - crop_width)
        x2 = w
    else:
        # fallback
        x1 = 0
        x2 = min(w, crop_width)
        
    strip = img[y_start:y_stop, x1:x2]
    return strip

def main():
    print(f"Loading Sonar data: {SL3_FILENAME}")
    try:
        sl3 = Sonar(SL3_FILENAME)
        sidescan = sl3.image("sidescan")
    except Exception as e:
        print(f"Error loading SL3 file: {e}")
        return

    # Load Lidar data
    lidar_csv_path = Path("/home/ktr/koki/lidar_motion_analysis/lidar_out.csv")
    print(f"Loading Lidar data: {lidar_csv_path}")
    try:
        lidar_df = pd.read_csv(lidar_csv_path)
    except Exception as e:
        print(f"Error loading Lidar CSV: {e}")
        return

    print(f"Loading List: {CSV_FILENAME}")
    try:
        # Load y1_list with specific column names as header is likely missing or specific format required
        # Based on previous code, content implies columns: id, y_start, y_stop, side
        # Assuming the CSV has headers as previous verification showed df['id'], etc.
        df = pd.read_csv(CSV_FILENAME)
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return

    print(f"Processing {len(df)} items...")

    # Data columns to interpolate (Only Y-axis related as per user request)
    lidar_cols = ['raw_y', 'smooth_y', 'vy', 'ay']
    
    # 2. ループ処理
    count = 0
    for index, row in df.iterrows():
        id_ = row['id']
        y_start = int(row['y_start'])
        y_stop = int(row['y_stop'])
        side = row['side']
        
        # 切り出し (ストリップ)
        strip = crop_strip(sidescan, y_start, y_stop, side, crop_width=TARGET_CROP_WIDTH)
        
        if strip is None or strip.size == 0:
            print(f"Skipping ID {id_}: Invalid crop range y={y_start}:{y_stop}")
            continue

        # --- Lidar Sync & Crop ---
        # 該当範囲のSonar timestampsを取得
        # sl3.df['datetime'] は全データのtimestamp (長さは sidescan画像の高さと一致するはず -> 実際は2倍の解像度があるケースがある)
        # 範囲外参照を防ぐ
        h_sonar_df = len(sl3.df)
        h_image = sidescan.shape[0]
        
        ratio = h_sonar_df / h_image
        
        # Scale indices to dataframe coordinates
        # y_start/stop are image indices
        df_y_start = int(y_start * ratio)
        df_y_stop = int(y_stop * ratio)
        
        valid_y_start = max(0, df_y_start)
        valid_y_stop = min(h_sonar_df, df_y_stop)
        
        if valid_y_start > valid_y_stop:
             valid_y_start, valid_y_stop = valid_y_stop, valid_y_start
             
        # Timestamp抽出
        sonar_ts_slice = sl3.df['datetime'].iloc[valid_y_start:valid_y_stop]
        
        # Convert to unix timestamp (seconds)
        sonar_ts_unix = sonar_ts_slice.astype('int64') / 1e9
        
        # Sync: Lidar = Sonar - 0.0 (No offset)
        target_lidar_ts = sonar_ts_unix - 0.0
        
        # Interpolate Lidar data for these timestamps
        # lidar_df['time'] is 'time' column
        lidar_source_time = lidar_df['time'].values
        
        cropped_lidar_data = {}
        cropped_lidar_data['timestamp_lidar'] = target_lidar_ts.values
        
        for col in lidar_cols:
            if col in lidar_df.columns:
                # np.interp(x, xp, fp)
                # left/right=nan implies valid lidar range only
                interp_val = np.interp(target_lidar_ts.values, lidar_source_time, lidar_df[col].values, left=np.nan, right=np.nan)
                cropped_lidar_data[col] = interp_val
            else:
                # If column missing (e.g. smooth_y), fill with NaN or check if we should fail
                # Assuming smooth_y is available as per user context
                cropped_lidar_data[col] = np.full_like(target_lidar_ts.values, np.nan)
                
        cropped_lidar_df = pd.DataFrame(cropped_lidar_data)
        
        
        # --- Transform (Flip) ---
        # 画像: strip = np.flipud(strip)
        # Pose: Reverse rows
        strip = np.flipud(strip)
        cropped_lidar_df = cropped_lidar_df.iloc[::-1].reset_index(drop=True)
        
        
        # 背景準備
        bg = load_background(BG_DIR, OUTPUT_SIZE)
        
        bg_h, bg_w = bg.shape[:2]
        strip_h, strip_w = strip.shape[:2]
        
        # --- Transform (Resize) ---
        # 画像リサイズ
        scale = OUTPUT_SIZE[0] / strip_w
        new_w = OUTPUT_SIZE[0]
        new_h = max(1, int(strip_h * scale))
        
        strip_pil = Image.fromarray(strip)
        strip_resized = strip_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        strip_arr = np.array(strip_resized)
        
        # Pose Resample
        # データ点数が strip_h (len(cropped_lidar_df)) から new_h に変わる
        # 行iがどこに対応するか線形補間
        
        orig_len = len(cropped_lidar_df)
        if orig_len > 1 and new_h > 0:
            # Resample indices
            # old grid: 0 .. orig_len-1
            # new grid: 0 .. new_h-1 mapped to old grid range
            x_old = np.linspace(0, orig_len - 1, orig_len)
            x_new = np.linspace(0, orig_len - 1, new_h)
            
            resized_lidar_data = {}
            for col in cropped_lidar_df.columns:
                vals = cropped_lidar_df[col].values
                # 補間
                resized_vals = np.interp(x_new, x_old, vals)
                resized_lidar_data[col] = resized_vals
            
            resized_lidar_df = pd.DataFrame(resized_lidar_data)
        else:
            # データがない、あるいは1点しかない場合はそのままかNaN埋め
            # new_hを作る
            resized_lidar_df = pd.DataFrame(np.nan, index=range(new_h), columns=cropped_lidar_df.columns)

        
        # --- Paste ---
        # 背景に貼り付け (Y位置はランダム、Xは中央)
        if bg_h > new_h:
            paste_y = random.randint(0, bg_h - new_h)
        else:
            paste_y = 0
        paste_y = 0 #!!!!!
            
        # 画像貼り付け
        out_img = bg.copy()
        try:
            h_paste = min(new_h, bg_h - paste_y)
            out_img[paste_y:paste_y+h_paste, 0:new_w] = strip_arr[:h_paste, :new_w]
        except ValueError as e:
            print(f"Error pasting ID {id_}: {e}")
            continue

        # Pose貼り付け (Full Background Frame)
        # 背景サイズのNaN DataFrameを作成
        final_pose_df = pd.DataFrame(np.nan, index=range(OUTPUT_SIZE[1]), columns=resized_lidar_df.columns)
        
        # 貼り付け位置にデータを代入
        # h_paste分だけ
        end_idx = paste_y + h_paste
        # resized_lidar_df の 0:h_paste を final_pose_df の paste_y:end_idx に入れる
        if h_paste > 0:
            # インデックスの整合性を合わせる必要がある
            # final_pose_df.iloc[paste_y:end_idx] = resized_lidar_df.iloc[:h_paste].values
            # pandas代入はindexがマッチしないといけない場合があるのでvaluesを使う
            final_pose_df.iloc[paste_y:end_idx, :] = resized_lidar_df.iloc[:h_paste, :].values

        # 保存
        out_path_img = OUT_DIR / f"{int(id_)}_y{y_start}_{side}_pasted.png"
        Image.fromarray(out_img).save(out_path_img)
        print(f"Saved Image: {out_path_img}")
        
        out_path_csv = OUT_DIR / f"{int(id_)}_y{y_start}_{side}_pasted_pose.csv"
        final_pose_df.to_csv(out_path_csv, index=False)
        print(f"Saved Pose: {out_path_csv}")
        
        count += 1

    print(f"Done. Processed {count} images.")

if __name__ == "__main__":
    main()
