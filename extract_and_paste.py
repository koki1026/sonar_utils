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
OUTPUT_SIZE = (640, 640)  # (Width, Height)

# 切り出す際の左右の幅 (make_image_data.py では 1280 だが、出力が 640 なので調整が必要か？)
# ここでは「指定されたSideの端から一定幅」を切り出すことにする
TARGET_CROP_WIDTH = 1280 # とりあえず元の解像度を維持して広く取る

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
    # 1. データ読み込み
    print(f"Loading Sonar data: {SL3_FILENAME}")
    try:
        sl3 = Sonar(SL3_FILENAME)
        sidescan = sl3.image("sidescan")
    except Exception as e:
        print(f"Error loading SL3 file: {e}")
        return

    print(f"Loading List: {CSV_FILENAME}")
    try:
        df = pd.read_csv(CSV_FILENAME)
    except Exception as e:
        print(f"Error loading CSV file: {e}")
        return

    print(f"Processing {len(df)} items...")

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
            
        # フリップ (make_image_data.py に倣う)
        strip = np.flipud(strip)
        
        # 背景準備
        bg = load_background(BG_DIR, OUTPUT_SIZE)
        
        # 合成
        # ストリップを背景のどこに置くか？
        # ソナー画像は縦方向が進行方向。ストリップは横長。
        # 今は単純に背景の上にストリップを「置く」。
        # 中央配置、あるいはランダム配置。
        
        bg_h, bg_w = bg.shape[:2]
        strip_h, strip_w = strip.shape[:2]
        
        # リサイズが必要か？
        # ストリップの幅が背景より大きい場合、縮小するか、クロップするか。
        # ユーザーは「640x640」と言っているので、ターゲットもそれに収まるサイズが望ましいが、
        # 対象物の大きさが不明。一旦、幅を640に合わせてリサイズする？
        # いや、ソナーの解像度を変えると意味が変わるかも。
        # ここでは「Left/Rightの1280幅」から切り出したストリップ(幅1280)を持っている。
        # 背景画像は640x640。
        # 幅が合わない。
        
        # 対策: ストリップの中心付近(対象がいるはず)を640幅で切り抜くか、リサイズするか。
        # ユーザーの「別の検知対象が入る」という課題からすると、広い範囲を切り出すと他が入る。
        # しかしX座標は不明。
        # とりあえず、ストリップをリサイズして幅640にする (=解像度が落ちる) か、
        # ストリップの中央640pxを使うか。
        # make_image_data.py では `crop_img` で 1280x1280 を切り出していた。
        # 今回は出力640。
        
        # 仮実装: ストリップを幅640にリサイズする (全体像を入れるため)。
        # アスペクト比を維持してリサイズ。
        # アスペクト比を維持してリサイズ
        scale = OUTPUT_SIZE[0] / strip_w
        new_w = OUTPUT_SIZE[0]
        new_h = max(1, int(strip_h * scale))
        
        strip_pil = Image.fromarray(strip)
        strip_resized = strip_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        strip_arr = np.array(strip_resized)
        
        # 背景に貼り付け (Y位置はランダム、Xは中央)
        # 背景画像(bg)はnumpy array
        
        # マスクを作成して貼り付ける必要があるかもしれないが、ソナー画像は矩形なのでそのまま上書きで良いか。
        # しかし「背景」の意味合いとしては、ターゲット以外の部分を背景画像にしたいはず。
        # ストリップ自体が矩形なので、そのまま貼ると背景が見えなくなる(その帯の部分だけ)。
        # これで「切り抜いて背景に貼り付け」の要件は満たせているか？
        # ユーザーの意図: 「検知対象が写っている範囲だけを切り出し」
        # -> ストリップ(Y範囲)には検知対象が含まれる。
        # これを背景に貼る。
        
        # Y位置を決める
        if bg_h > new_h:
            paste_y = random.randint(0, bg_h - new_h)
        else:
            paste_y = 0
            
        # 貼り付け
        # numpyスライスで代入
        out_img = bg.copy()
        try:
            # 範囲外チェック
            h_paste = min(new_h, bg_h - paste_y)
            out_img[paste_y:paste_y+h_paste, 0:new_w] = strip_arr[:h_paste, :new_w]
        except ValueError as e:
            print(f"Error pasting ID {id_}: {e}")
            continue

        # 保存
        save_path = OUT_DIR / f"{int(id_)}_y{y_start}_{side}_pasted.png"
        Image.fromarray(out_img).save(save_path)
        print(f"Saved: {save_path}")
        count += 1

    print(f"Done. Processed {count} images.")

if __name__ == "__main__":
    main()
