import cv2
import os
import random

date = "2025-08-31_20.38.14"
# ==== 入出力ディレクトリ ====
IMG_DIR = f"{date}/data/images/val"
LBL_DIR = f"{date}/data/labels/val"

OUT_IMG_DIR = f"{date}/data/images/val"
OUT_LBL_DIR = f"{date}/data/labels/val"
os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_LBL_DIR, exist_ok=True)

# ==== パラメータ ====
PAD_RATIO = 0.5   # bbox高さに対する上下余白比
N_GEN = 37       # 生成枚数
MAX_TRIES = 60    # 1枚あたりのランダム試行回数

def load_labels(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) == 5:
                c, xc, yc, w, h = map(float, p)
                boxes.append((int(c), xc, yc, w, h))
    return boxes

def save_labels(path, boxes):
    with open(path, "w") as f:
        for c, xc, yc, w, h in boxes:
            f.write(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

def yolo_to_pixel(xc, yc, w, h, W, H):
    x1 = int((xc - w/2) * W)
    y1 = int((yc - h/2) * H)
    x2 = int((xc + w/2) * W)
    y2 = int((yc + h/2) * H)
    return x1, y1, x2, y2

def pixel_to_yolo(x1, y1, x2, y2, W, H, cls):
    # クリップ（負の値やはみ出し対策）
    x1 = max(0, min(W, x1)); x2 = max(0, min(W, x2))
    y1 = max(0, min(H, y1)); y2 = max(0, min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    xc = (x1 + x2) / 2 / W
    yc = (y1 + y2) / 2 / H
    w  = (x2 - x1) / W
    h  = (y2 - y1) / H
    return (cls, xc, yc, w, h)

def crop_band(img, box, pad_ratio):
    """元bboxを基準に上下padを足した帯(全幅)を切り出す"""
    H, W, _ = img.shape
    cls, xc, yc, bw, bh = box
    _, y1, _, y2 = yolo_to_pixel(xc, yc, bw, bh, W, H)
    pad = int(bh * H * pad_ratio)
    y1 = max(0, y1 - pad)
    y2 = min(H, y2 + pad)
    return img[y1:y2, :], y1, y2  # 帯画像, 帯の元画像内top/bottom(y)

def boxes_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)

def any_overlap(box, box_list):
    return any(boxes_overlap(box, b) for b in box_list)

def shift_boxes_from_band(src_boxes, band_top, band_bottom, paste_top, dst_h, dst_w):
    """
    元画像のbbox群のうち、帯(y∈[band_top, band_bottom])と重なる部分を
    貼り付け先座標系に変換して返す（クリップ付き）。
    """
    shifted = []
    for cls, xc, yc, w, h in src_boxes:
        x1, y1, x2, y2 = yolo_to_pixel(xc, yc, w, h, dst_w, dst_h)
        # 帯と重なりがあるか
        if y2 <= band_top or y1 >= band_bottom:
            continue
        # 帯内にクリップ
        y1_clip = max(y1, band_top)
        y2_clip = min(y2, band_bottom)
        # 帯→貼り付け先へのyオフセット
        offset = paste_top - band_top
        new_y1 = y1_clip + offset
        new_y2 = y2_clip + offset
        new_box = pixel_to_yolo(x1, new_y1, x2, new_y2, dst_w, dst_h, cls)
        if new_box is not None:
            shifted.append(new_box)
    return shifted

# ==== メイン処理 ====
all_imgs = [f for f in os.listdir(IMG_DIR) if f.endswith(".png")]

for i in range(N_GEN):
    # 切り出し元・貼り付け先をランダムに選択
    if len(all_imgs) < 2:
        break
    src_name, dst_name = random.sample(all_imgs, 2)

    src_img = cv2.imread(os.path.join(IMG_DIR, src_name))
    dst_img = cv2.imread(os.path.join(IMG_DIR, dst_name))
    if src_img is None or dst_img is None:
        continue

    src_lbl = load_labels(os.path.join(LBL_DIR, src_name.replace(".png", ".txt")))
    dst_lbl = load_labels(os.path.join(LBL_DIR, dst_name.replace(".png", ".txt")))
    if not src_lbl:
        continue

    # 帯抽出（基準としてsrcの最初のbboxを使用）
    band_img, band_top, band_bottom = crop_band(src_img, src_lbl[0], PAD_RATIO)
    band_h = band_bottom - band_top
    H, W, _ = dst_img.shape
    if band_h <= 0 or band_h > H:
        continue

    # 貼り付け先の既存bbox（ピクセル座標）
    dst_boxes_px = [yolo_to_pixel(xc, yc, w, h, W, H) for _, xc, yc, w, h in dst_lbl]

    placed = False
    for _ in range(MAX_TRIES):
        # 候補位置（y方向のみ）。帯は全幅で貼る。
        top = random.randint(0, max(0, H - band_h))
        bottom = top + band_h
        band_rect_dst = (0, top, W, bottom)

        # 1) 帯自体が既存bboxと重ならないこと
        if any_overlap(band_rect_dst, dst_boxes_px):
            continue

        # 2) 帯に由来する新しいbbox群を座標変換
        new_boxes = shift_boxes_from_band(src_lbl, band_top, band_bottom, top, H, W)
        if not new_boxes:
            # 帯は置けるが物体が帯に含まれていない/クリップで消えた
            continue

        # 3) 念のため：新規bboxが既存bboxと重ならないこと（ダブルチェック）
        new_boxes_px = [yolo_to_pixel(xc, yc, w, h, W, H) for _, xc, yc, w, h in new_boxes]
        if any(any_overlap(nb, dst_boxes_px) for nb in new_boxes_px):
            continue

        # ここまで来たら貼付けOK
        dst_img[top:bottom, :] = band_img
        dst_lbl.extend(new_boxes)
        placed = True
        break

    if not placed:
        print(f"⚠ 配置できずスキップ: {dst_name}")
        continue

    # 保存
    out_img = f"pasted_{src_name[:-4]}_{dst_name[:-4]}.png"
    out_lbl = f"pasted_{src_name[:-4]}_{dst_name[:-4]}.txt"
    cv2.imwrite(os.path.join(OUT_IMG_DIR, out_img), dst_img)
    save_labels(os.path.join(OUT_LBL_DIR, out_lbl), dst_lbl)
    print(f"💾 保存: {out_img}, {out_lbl}")