import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).parent.parent
sys.path.append(str(root_dir))
sys.path.append(str(root_dir / "detect_models"))

# PATCH FIRST
import ultralytics.utils.checks
original_check = ultralytics.utils.checks.check_requirements

def patched_check_requirements(requirements, exclude=(), install=True, cmds=""):
    # print(f"Checking reqs: {requirements}")
    if isinstance(requirements, str):
        requirements = [requirements]
    if requirements and any("custom_layers" in r for r in requirements):
        # print("Bypassing custom_layers check")
        return True
    return original_check(requirements, exclude, install, cmds)

ultralytics.utils.checks.check_requirements = patched_check_requirements

# NOW import custom layers (which might import ultralytics)
from detect_models.custom_layers.fastc2f import FastC2f
from detect_models.custom_layers.detectsa import DetectSA
from ultralytics import YOLO

def main():
    model_path = root_dir / "runs_ssyolo_sssd/ssyolo_repro_run4/weights/best.pt"
    data_path = root_dir / "detect_models/dataset/SSSD_repro/sssd.yaml"
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print("Starting validation on CPU...")
    metrics = model.val(data=data_path, device='cpu', split='val', batch=4, project='runs_val', name='ssyolo_best_repro')
    
    print("\nValidation Complete.")
    print(f"mAP50: {metrics.box.map50}")
    print(f"Precision: {metrics.box.mp}")
    print(f"Recall: {metrics.box.mr}")
    
    # Class-wise results should be printed by the library, but we can access them via metrics if needed
    print("\nClass Indices:", metrics.box.ap_class_index)
    print("Class Maps (50):", metrics.box.map50s)

if __name__ == "__main__":
    main()
