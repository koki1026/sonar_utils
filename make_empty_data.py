from sonarlight import Sonar
from PIL import Image
import pandas as pd
import numpy as np
import os

# === 基本設定 ===
date = "2025-08-31_20.38.14"
filename = f"./{date}/Sonar_{date}.sl3"
out_dir = f"./{date}/data/train&val_data/empty"
os.makedirs(out_dir, exist_ok=True)

crop_size = 1280
n_images = 100   # 生成したい空画像の枚数

# === データ読み込み ===
sl3 = Sonar(filename)
sidescan = sl3.image("sidescan")

df = pd.read_csv(f"./{date}/y1_list.csv")
y_boxes = df[["y_start", "y_stop"]].to_numpy()

H, W = sidescan.shape[:2]

# === 「物体がある」範囲を統合 ===
intervals = sorted([tuple(b) for b in y_boxes])
merged = []
for s, e in intervals:
    if not merged or s > merged[-1][1]:
        merged.append([s, e])
    else:
        merged[-1][1] = max(merged[-1][1], e)

# === 「物体がない」領域を作成 ===
safe = []
prev = 0
for s, e in merged:
    if s - prev >= crop_size:
        safe.append((prev, s - crop_size))  # crop_size の分だけ下端をずらす
    prev = max(prev, e)
if H - prev >= crop_size:
    safe.append((prev, H - crop_size))

if not safe:
    raise ValueError("物体を避けて1280x1280を切り出せる領域がありません")

# === 切り出し関数 ===
def crop_clear(img, y1, side, size=1280):
    h, w = img.shape[:2]
    if side == "left":
        x1 = 0
    elif side == "right":
        x1 = max(w - size, 0)
    else:  # fallback center
        x1 = max((w - size) // 2, 0)
    return img[y1:y1+size, x1:x1+size]

# === ランダム切り出し ===
for i in range(n_images):
    # 安全領域からランダムに選択
    y_min, y_max = safe[np.random.randint(len(safe))]
    y1 = np.random.randint(y_min, y_max + 1)

    side = "right"
    patch = crop_clear(sidescan, y1, side, crop_size)

    Image.fromarray(patch).save(os.path.join(out_dir, f"empty_{y1}.png"))

print(f"✅ {n_images} 枚の “空” 画像を {out_dir} に保存しました")