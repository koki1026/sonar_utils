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
        out_path = out_dir / f"{int(id_)}_y{y1_}_{mode_}.png"
        # タイトルをid_にする
        Image.fromarray(crop_flipud).save(out_path)
        print("Saved:", out_path)

save_cropped_images(sidescan, y1_array)