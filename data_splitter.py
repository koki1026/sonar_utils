import os
import random
import shutil


date = "2025-08-31_20.38.14"
src_img_dir = f"../{date}/data/all/images"
src_lbl_dir = f"../{date}/data/all/labels"

dst_train_img_dir = f"../{date}/data/images/train"
dst_train_lbl_dir = f"../{date}/data/labels/train"
dst_val_img_dir = f"../{date}/data/images/val"
dst_val_lbl_dir = f"../{date}/data/labels/val"
dst_test_img_dir = f"../{date}/data/images/test"
dst_test_lbl_dir = f"../{date}/data/labels/test"

split_ratios = (0.7, 0.2, 0.1)  # train, val, test
random_seed = 42

for d in [dst_train_img_dir, dst_train_lbl_dir, dst_val_img_dir, dst_val_lbl_dir, dst_test_img_dir, dst_test_lbl_dir]:
    os.makedirs(d, exist_ok=True)

all_images = [f for f in os.listdir(src_img_dir) if f.endswith(".png")]
random.seed(random_seed)
random.shuffle(all_images)

n_train = int(len(all_images) * split_ratios[0])
n_val = int(len(all_images) * split_ratios[1])
train_imgs = all_images[:n_train]
val_imgs = all_images[n_train:n_train+n_val]
test_imgs = all_images[n_train+n_val:]

def copy_pair(img_list, dst_img_dir, dst_lbl_dir):
    for img_name in img_list:
        lbl_name = img_name.replace(".png", ".txt")
        src_img_path = os.path.join(src_img_dir, img_name)
        src_lbl_path = os.path.join(src_lbl_dir, lbl_name)

        dst_img_path = os.path.join(dst_img_dir, img_name)
        dst_lbl_path = os.path.join(dst_lbl_dir, lbl_name)

        shutil.copy2(src_img_path, dst_img_path)
        if os.path.exists(src_lbl_path):
            shutil.copy2(src_lbl_path, dst_lbl_path)

copy_pair(train_imgs, dst_train_img_dir, dst_train_lbl_dir)
copy_pair(val_imgs, dst_val_img_dir, dst_val_lbl_dir)
copy_pair(test_imgs, dst_test_img_dir, dst_test_lbl_dir)

print(f"Data split completed: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test images.")