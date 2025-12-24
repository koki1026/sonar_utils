# ラベル付けした1280x1280画像からbboxを切り出して保存する
import os
import cv2

date = "2025-08-31_20.38.14"
# ====== 入出力ディレクトリ ======
IMG_DIR = f"{date}/data/images/train"   # cropped_xxxxx.png が入っている場所
LBL_DIR = f"{date}/data/labels/train"   # cropped_xxxxx.txt が入っている場所
OUT_DIR = f"{date}/data/bboxes"   # bboxを切り出して保存する場所

os.makedirs(OUT_DIR, exist_ok=True)

# ====== YOLOラベル読み込み ======
def load_labels(label_path):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, xc, yc, w, h = map(float, parts)
            boxes.append((int(cls), xc, yc, w, h))
    return boxes

# ====== YOLO座標変換 ======
def yolo_to_pixel(xc, yc, w, h, img_w, img_h):
    x1 = int((xc - w/2) * img_w)
    y1 = int((yc - h/2) * img_h)
    x2 = int((xc + w/2) * img_w)
    y2 = int((yc + h/2) * img_h)
    return x1, y1, x2, y2

# ====== メイン処理 ======
all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith(".png")]

for img_file in all_imgs:
    label_file = img_file.replace(".png", ".txt")
    img_path = os.path.join(IMG_DIR, img_file)
    lbl_path = os.path.join(LBL_DIR, label_file)

    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w, _ = img.shape

    boxes = load_labels(lbl_path)

    for i, (cls, xc, yc, bw, bh) in enumerate(boxes):
        x1, y1, x2, y2 = yolo_to_pixel(xc, yc, bw, bh, w, h)

        # bbox領域を切り出し
        crop = img[y1:y2, x1:x2]

        # 保存名: bbox_cropped_xxxxx_i.png
        out_name = f"bbox_{img_file.replace('.png','')}_{i}.png"
        out_path = os.path.join(OUT_DIR, out_name)

        cv2.imwrite(out_path, crop)

print("✅ BBox cropping done!")