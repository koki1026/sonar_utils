
import os
import shutil
import cv2
import yaml
import numpy as np
import albumentations as A
import argparse
from pathlib import Path
from tqdm import tqdm

def create_sssd_v2(sctd_root, custom_root, ijira_root, output_root, augment_count, aug_params):
    output_root = Path(output_root)
    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    
    # 1. Setup Augmentation Pipeline
    transforms = []
    
    # Rotation
    if aug_params.get('p_rotate', 0) > 0:
        limit = aug_params.get('limit_rotate', 20)
        transforms.append(A.Rotate(limit=limit, p=aug_params['p_rotate']))
        
    # Flips
    if aug_params.get('p_hflip', 0) > 0:
        transforms.append(A.HorizontalFlip(p=aug_params['p_hflip']))
    if aug_params.get('p_vflip', 0) > 0:
        transforms.append(A.VerticalFlip(p=aug_params['p_vflip']))
        
    # Brightness & Contrast
    p_bc = aug_params.get('p_brightness_contrast', 0)
    if p_bc > 0:
        limit_b = aug_params.get('limit_brightness', 0.2)
        limit_c = aug_params.get('limit_contrast', 0.2)
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=limit_b, 
            contrast_limit=limit_c, 
            p=p_bc
        ))
        
    # Noise
    if aug_params.get('p_noise', 0) > 0:
        transforms.append(A.GaussNoise(p=aug_params['p_noise']))
        
    # Blur
    if aug_params.get('p_blur', 0) > 0:
        transforms.append(A.OneOf([
            A.MotionBlur(p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
            A.Blur(blur_limit=3, p=1.0),
        ], p=aug_params['p_blur']))

    transform = A.Compose(transforms, bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    if output_root.exists():
        print(f"Cleaning existing output: {output_root}")
        shutil.rmtree(output_root)
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 2. Process Datasets
    # Helper to process a directory
    def process_dataset(root, name, class_offset=0, force_class_id=None):
        if not root: return 0
        root = Path(root)
        # Recursive search for images
        image_files = list(root.rglob("*.jpg")) + list(root.rglob("*.png"))
        print(f"Processing {name}: {len(image_files)} images...")
        
        count = 0
        for img_path in tqdm(image_files, desc=name):
            # Find corresponding label
            # Logic: If image is in root/images/train/foo.jpg, label is in root/labels/train/foo.txt
            # We assume parallel structure check: replace 'images' with 'labels' in path logic
            
            # General approach: try to mirror path structure relative to root
            try:
                rel_path = img_path.relative_to(root)
                # If path starts with 'images', replace with 'labels'
                if str(rel_path).startswith('images'):
                     # This handles images/train/foo.jpg -> labels/train/foo.txt
                     parts = list(rel_path.parts)
                     parts[0] = 'labels'
                     lbl_rel = Path(*parts).with_suffix('.txt')
                     lbl_path = root / lbl_rel
                else:
                     # Fallback check
                     lbl_path = root / "labels" / (img_path.stem + ".txt")
            except ValueError:
                 lbl_path = root / "labels" / (img_path.stem + ".txt")

            if not lbl_path.exists():
                # Checking flat structure fallback
                lbl_path_flat = root / "labels" / (img_path.stem + ".txt")
                if lbl_path_flat.exists():
                    lbl_path = lbl_path_flat
                else:
                    continue
                
            process_image(img_path, lbl_path, images_dir, labels_dir, transform, augment_count, class_offset, force_class_id, prefix=name)
            count += 1
        return count

    total_images = 0
    # SCTD: offset 0 (0->0, 1->1, 2->2)
    total_images += process_dataset(sctd_root, "sctd", class_offset=0)   
    
    # Custom (Pool): Force Class 3 (User said same ID)
    total_images += process_dataset(custom_root, "pool", force_class_id=3) 
    
    # Ijira: Force Class 3 (User said same ID)
    total_images += process_dataset(ijira_root, "ijira", force_class_id=3) 

    # 3. Create data.yaml
    data_yaml = {
        'path': str(output_root.absolute()),
        'train': 'images',
        'val': 'images', 
        'nc': 4,
        'names': ['aircraft', 'ship', 'human', 'custom_target']
    }
    
    with open(output_root / "sssd.yaml", "w") as f:
        yaml.dump(data_yaml, f)
        
    print(f"\nSSSD v2 Creation Complete.")
    print(f"Total base images processed: {total_images}")
    print(f"Total output images (base + {augment_count}x aug): ~{total_images * (1 + augment_count)}")
    print(f"Output location: {output_root}")


def process_image(img_path, lbl_path, out_img_dir, out_lbl_dir, transform, aug_count, class_offset, force_class_id, prefix):
    image = cv2.imread(str(img_path))
    if image is None: return
    
    bboxes = []
    class_labels = []
    
    try:
        with open(lbl_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                src_cls = int(parts[0])
                
                if force_class_id is not None:
                    cls = force_class_id
                else:
                    cls = src_cls + class_offset
                
                # YOLO format: cls xc yc w h
                xc, yc, bw, bh = map(float, parts[1:5])
                bboxes.append([xc, yc, bw, bh])
                class_labels.append(cls)
    except Exception as e:
        print(f"Error reading labels {lbl_path}: {e}")
        return

    # Check if valid bboxes exist
    if not bboxes: return

    # Save Original
    base_name = f"{prefix}_{img_path.path_stem if hasattr(img_path, 'path_stem') else img_path.stem}"
    # Correction: .stem works on Path. 
    # Use parent folder name to avoid collision if same filename exists in train/val? 
    # Prefix "sctd", "ijira", "pool" handles dataset collision.
    # Within dataset, filenames should be unique or use relative path hashing.
    # Simple base_name with prefix is likely enough as datasets usually have unique IDs.
    
    save_item(image, bboxes, class_labels, out_img_dir / f"{base_name}.jpg", out_lbl_dir / f"{base_name}.txt")
    
    # Augment
    for i in range(aug_count):
        try:
            transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            t_image = transformed['image']
            t_bboxes = transformed['bboxes']
            t_cls = transformed['class_labels']
            
            if len(t_bboxes) > 0:
                save_item(t_image, t_bboxes, t_cls, 
                          out_img_dir / f"{base_name}_aug{i}.jpg", 
                          out_lbl_dir / f"{base_name}_aug{i}.txt")
        except Exception as e:
            # Augmentation might fail or result in empty bboxes
            pass

def save_item(image, bboxes, class_labels, img_path, lbl_path):
    cv2.imwrite(str(img_path), image)
    with open(lbl_path, "w") as f:
        for bbox, cls in zip(bboxes, class_labels):
            # Clip bbox to [0, 1] - essential for YOLO
            xc, yc, bw, bh = bbox
            xc = max(0, min(1, xc))
            yc = max(0, min(1, yc))
            bw = max(0, min(1, bw))
            bh = max(0, min(1, bh))
            
            line = f"{int(cls)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"
            f.write(line)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create SSSD v2 Dataset with Advanced Augmentation")
    
    # Input/Output
    parser.add_argument("--sctd-root", default="/home/ares-22/koki/detect_models/dataset/SCTD_compat", help="Path to SCTD dataset")
    parser.add_argument("--pool-root", default="/home/ares-22/koki/dataset_prep/data", help="Path to Pool dataset")
    parser.add_argument("--ijira-root", default="/home/ares-22/koki/Ijira/all", help="Path to Ijira dataset")
    parser.add_argument("--output", default="/home/ares-22/koki/detect_models/dataset/SSSD_v2", help="Output directory")
    
    # Augmentation Count
    parser.add_argument("--aug-count", type=int, default=5, help="Number of augmented copies per image")
    
    # Augmentation Probabilities & Limits
    parser.add_argument("--p-rotate", type=float, default=0.5, help="Probability of rotation")
    parser.add_argument("--limit-rotate", type=int, default=20, help="Rotation limit in degrees")
    
    parser.add_argument("--p-hflip", type=float, default=0.5, help="Probability of horizontal flip")
    parser.add_argument("--p-vflip", type=float, default=0.5, help="Probability of vertical flip")
    
    parser.add_argument("--p-brightness-contrast", type=float, default=0.2, help="Probability of Brightness/Contrast adjustment")
    parser.add_argument("--limit-brightness", type=float, default=0.2, help="Brightness limit")
    parser.add_argument("--limit-contrast", type=float, default=0.2, help="Contrast limit")
    
    parser.add_argument("--p-noise", type=float, default=0.2, help="Probability of Gaussian Noise")
    parser.add_argument("--p-blur", type=float, default=0.2, help="Probability of Blur")
    
    args = parser.parse_args()
    
    aug_params = {
        'p_rotate': args.p_rotate,
        'limit_rotate': args.limit_rotate,
        'p_hflip': args.p_hflip,
        'p_vflip': args.p_vflip,
        'p_brightness_contrast': args.p_brightness_contrast,
        'limit_brightness': args.limit_brightness,
        'limit_contrast': args.limit_contrast,
        'p_noise': args.p_noise,
        'p_blur': args.p_blur
    }
    
    print("Augmentation Parameters:")
    for k, v in aug_params.items():
        print(f"  {k}: {v}")
        
    create_sssd_v2(
        sctd_root=args.sctd_root,
        custom_root=args.pool_root,
        ijira_root=args.ijira_root,
        output_root=args.output,
        augment_count=args.aug_count,
        aug_params=aug_params
    )
