# SSSD Reproduction Tools

This directory contains the necessary scripts and configurations to replicate the SSSD dataset generation and SS-YOLO training.

## Directory Structure
- `tools/`: Scripts for dataset creation, automation, and validation.
- `configs/`: YOLO model configuration files (yaml).
- `custom_layers/`: Custom PyTorch layers required for SS-YOLO (FastC2f, DetectSA).

## 1. Setup
Ensure dependencies are installed:
```bash
pip install ultralytics albumentations opencv-python tqdm
```

## 2. Dataset Generation
Use `create_sssd_v2.py` to generate the SSSD dataset by merging SCTD, Pool, and Ijira data.

**Usage:**
```bash
python sssd_tools/tools/create_sssd_v2.py \
    --sctd-root /path/to/SCTD_compat \
    --pool-root /path/to/pool_data \
    --ijira-root /path/to/Ijira/all \
    --output /path/to/save/SSSD_v2 
```
*Note: Adjust the paths to match your local environment.*

## 3. Training SS-YOLO
To train SS-YOLO, you must ensure the `custom_layers` module is importable.

**Recommended Training Command (CLI):**
Create a training script or use the CLI with PYTHONPATH set.

```bash
# Example from the root of sonar_utils (or where this folder is placed)
export PYTHONPATH=$PYTHONPATH:. 
yolo task=detect mode=train \
    model=sssd_tools/configs/ssyolo_sssd.yaml \
    data=/path/to/save/SSSD_v2/sssd.yaml \
    epochs=50 batch=8 img=640 name=ssyolo_sssd_repro
```

## 4. Automated Optimization (Optional)
If you want to run the automated optimization loop:
1. Edit `sssd_tools/tools/auto_optimizer.py` to set your `external_root` (for archiving) and dataset paths.
2. Run:
```bash
python sssd_tools/tools/auto_optimizer.py
```
