
import os
import time
import shutil
import argparse
import random
import yaml
import pandas as pd
import subprocess
from pathlib import Path
from ultralytics import YOLO

# Constants
Initial_Params = {
    'p_rotate': 0.5,
    'limit_rotate': 20,
    'p_hflip': 0.5,
    'p_vflip': 0.5,
    'p_brightness_contrast': 0.2,
    'limit_contrast': 0.2,
    'p_noise': 0.2,
    'p_blur': 0.2,
    'aug_count': 5
}

def load_results(run_dir):
    """Load results.csv and get best Recall."""
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return 0.0
    
    df = pd.read_csv(csv_path)
    # Column names often have spaces, strip them
    df.columns = [c.strip() for c in df.columns]
    
    # metrics/recall(B) is overall recall
    if 'metrics/recall(B)' in df.columns:
        return df['metrics/recall(B)'].max()
    return 0.0

def get_class_metrics(model_path, data_yaml):
    """Run validation to get per-class recall for Human."""
    try:
        model = YOLO(model_path)
        metrics = model.val(data=data_yaml, split='val', verbose=False)
        
        # Access per-class results
        # metrics.box.maps is array of shape (nc,)
        # metrics.box.r is array of shape (nc,) ?? No, metrics.box.r is usually overall?
        # Ultralytics metrics object structure:
        # metrics.box.class_result(i) -> give p, r, ap50, ap50-95
        
        # We want Class 2 (Human-SCTD) and Class 3 (Human-Custom)
        # Note: Class indices depend on data.yaml names order.
        # SSSD: ['aircraft', 'ship', 'human', 'custom_target'] -> 2 and 3
        
        r2 = metrics.box.r[2] if len(metrics.box.r) > 2 else 0
        r3 = metrics.box.r[3] if len(metrics.box.r) > 3 else 0
        
        return (r2 + r3) / 2.0  # Average Human Recall
    except Exception as e:
        print(f"Validation failed: {e}")
        return 0.0

def archive_dataset(dataset_path, external_root, version_id, meta):
    """Move dataset to external drive and save meta."""
    dest = external_root / f"SSSD_v{version_id}"
    if dest.exists():
        print(f"Warning: {dest} exists. Skipping Move.")
        return
    
    print(f"Archiving {dataset_path} to {dest}...")
    try:
        shutil.move(str(dataset_path), str(dest))
        
        # Save Meta
        with open(dest / "meta.yaml", "w") as f:
            yaml.dump(meta, f)
            
    except Exception as e:
        print(f"Archive failed (Permission?): {e}")

def optimize_params(current_params, last_recall):
    """Heuristic optimization of augmentation params."""
    new_params = current_params.copy()
    
    # Strategy:
    # If Recall is low (< 0.5), we might be overfitting to simple samples or underfitting?
    # If overfitting (Training loss low, Val low), we need MORE augmentation.
    # If underfitting (Training loss high), we need LESS augmentation or more epochs.
    
    # Assuming standard behavior: Low Recall on small objects -> Needs more robust features -> More Contrast, More Rotation?
    # But too much aug can hurt.
    
    # Random Mutation approach
    mutation_key = random.choice([k for k in new_params.keys() if 'p_' in k or 'limit' in k])
    
    if last_recall < 0.6:
        print("Recall is Low. Increasing diversity.")
        change = 0.1 if 'p_' in mutation_key else 5
        new_params[mutation_key] += change
    elif last_recall > 0.85:
        print("Recall is High. Reducing difficulty slightly to polish?")
        change = -0.05 if 'p_' in mutation_key else -2
        new_params[mutation_key] += change
    else:
        # Random walk
        change = random.choice([0.05, -0.05]) if 'p_' in mutation_key else random.choice([2, -2])
        new_params[mutation_key] += change

    # Clip
    if 'p_' in mutation_key:
        new_params[mutation_key] = max(0.0, min(1.0, new_params[mutation_key]))
    
    return new_params

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-root", default="/media/aress-22/iasl-data-006/SSSD_Archives")
    parser.add_argument("--dataset-root", default="/home/ares-22/koki/detect_models/dataset/SSSD_v2")
    parser.add_argument("--loops", type=int, default=10)
    args = parser.parse_args()

    external_path = Path(args.external_root)
    dataset_path = Path(args.dataset_root)
    
    # Check Permission
    if not os.access(external_path.parent, os.W_OK):
        print(f"CRITICAL: No write access to {external_path.parent}. Attempting to use local Archive fallback.")
        external_path = Path("SSSD_Archives_Local")
        external_path.mkdir(exist_ok=True)
    else:
        external_path.mkdir(parents=True, exist_ok=True)

    current_params = Initial_Params
    
    # 0. Wait for current training? (Skipped for simplicity, assuming user starts this AFTER current run)
    
    for i in range(args.loops):
        print(f"\n=== Loop {i+1}/{args.loops} ===")
        
        # 1. Generate Dataset
        print(f"Generating Dataset with params: {current_params}")
        # Call create_sssd_v2.py
        cmd = [
            "python", "tools/create_sssd_v2.py",
            "--output", str(dataset_path),
            "--aug-count", str(current_params['aug_count']),
            "--p-rotate", str(current_params['p_rotate']),
            "--limit-rotate", str(current_params['limit_rotate']),
            "--p-brightness-contrast", str(current_params['p_brightness_contrast']),
            "--limit-contrast", str(current_params['limit_contrast']),
            "--p-noise", str(current_params['p_noise']),
             # Add other mappings if needed, relying on defaults for now or expanding dict
        ]
        subprocess.run(cmd, check=True)
        
        # 2. Train
        run_name = f"auto_opt_loop_{i}"
        print(f"Training {run_name}...")
        try:
            subprocess.run([
                "python", "detect_models/ssyolo/train_ssyolo.py",
                "--data", str(dataset_path / "sssd.yaml"),
                "--epochs", "50", # Quick experiments
                "--batch", "2",
                "--project", "runs_auto_opt",
                "--name", run_name
            ], check=True)
        except subprocess.CalledProcessError:
            print("Training failed. Retrying loop...")
            continue
            
        # 3. Analyze
        run_dir = Path(f"runs_auto_opt/{run_name}")
        best_model = run_dir / "weights/best.pt"
        recall = get_class_metrics(best_model, dataset_path / "sssd.yaml")
        print(f"Result Recall (Human): {recall:.4f}")
        
        # 4. Archive
        meta = {
            'params': current_params,
            'result_recall_human': float(recall),
            'model_path': str(run_dir.absolute())
        }
        archive_dataset(dataset_path, external_path, i, meta)
        
        # 5. Optimize
        current_params = optimize_params(current_params, recall)
        
        print("Sleeping 60s...")
        time.sleep(60)

if __name__ == "__main__":
    main()
