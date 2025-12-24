import os
import random
import cv2

date = "2025-08-31_20.38.14"

# ==== ディレクトリ ====
IMG_IN_DIR = f"{date}/data/images/val"
LBL_IN_DIR = f"{date}/data/labels/val"

IMG_OUT_DIR = f"{date}/data/images/val"
LBL_OUT_DIR = f"{date}/data/labels/val"

os.makedirs(IMG_OUT_DIR, exist_ok=True)
os.makedirs(LBL_OUT_DIR, exist_ok=True)

IMG_SIZE = 1280

# ==== 生成枚数 ====
N_VERT = 11    # 上下反転
N_HORZ = 12    # 左右反転
N_BOTH = 6    # 両方反転

def load_labels(label_path):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls, xc, yc, w, h = map(float, parts)
                boxes.append((int(cls), xc, yc, w, h))
    return boxes

def save_labels(label_path, boxes):
    with open(label_path, "w") as f:
        for cls, xc, yc, w, h in boxes:
            f.write(f"{cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

def flip_boxes(boxes, mode):
    """YOLO形式のboxを反転後の座標に変換"""
    flipped = []
    for cls, xc, yc, w, h in boxes:
        if mode == "vertical":     # 上下
            flipped.append((cls, xc, 1 - yc, w, h))
        elif mode == "horizontal": # 左右
            flipped.append((cls, 1 - xc, yc, w, h))
        elif mode == "both":       # 両方
            flipped.append((cls, 1 - xc, 1 - yc, w, h))
    return flipped

def augment_flip(img_names, mode, n_gen):
    if n_gen <= 0:
        return
    chosen = random.sample(img_names, min(n_gen, len(img_names)))
    for name in chosen:
        img_path = os.path.join(IMG_IN_DIR, name)
        lbl_path = os.path.join(LBL_IN_DIR, name.replace(".png", ".txt"))

        img = cv2.imread(img_path)
        if img is None:
            continue

        boxes = load_labels(lbl_path)

        if mode == "vertical":
            flipped_img = cv2.flip(img, 0)
        elif mode == "horizontal":
            flipped_img = cv2.flip(img, 1)
        else:  # both
            flipped_img = cv2.flip(img, -1)

        new_boxes = flip_boxes(boxes, mode)

        out_img_name = f"{mode}_{name}"
        out_lbl_name = f"{mode}_{name.replace('.png', '.txt')}"

        cv2.imwrite(os.path.join(IMG_OUT_DIR, out_img_name), flipped_img)
        save_labels(os.path.join(LBL_OUT_DIR, out_lbl_name), new_boxes)

        print(f"💾 {mode}: {out_img_name}, {out_lbl_name}")

# ==== メイン ====
all_imgs = [f for f in os.listdir(IMG_IN_DIR) if f.endswith(".png")]

augment_flip(all_imgs, "vertical", N_VERT)
augment_flip(all_imgs, "horizontal", N_HORZ)
augment_flip(all_imgs, "both", N_BOTH)