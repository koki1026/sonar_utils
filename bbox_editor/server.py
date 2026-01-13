from flask import Flask, render_template, jsonify, send_from_directory, request
import os
import glob
from pathlib import Path
import pandas as pd

app = Flask(__name__)

# Configuration
BASE_DIR = Path(__file__).resolve().parent
# BASE_DIR is .../sonar_utils/sonar_viewer

# Define Datasets
# Key: Folder Name (gidai3-1 etc)
# Timestamp is used for CSV path in 'pool'
# Image path is in 'sonar_utils/{Folder}/data/pasted_images_all'

DATASETS_CONFIG = {
    "gidai3-1": {
        "timestamp": "2025-12-17_22.12.15",
        "csv_path": Path("/home/koki22/make_data/pool/2025-12-17_22.12.15/y1_list_wight.csv"),
        "img_dir": Path("/home/koki22/make_data/pool/gidai3-1/data/pasted_images_right")
    },
    "gidai3-2": {
        "timestamp": "2025-12-17_22.52.22",
        "csv_path": Path("/home/koki22/make_data/pool/2025-12-17_22.52.22/y1_list_wight.csv"),
        "img_dir": Path("/home/koki22/make_data/pool/gidai3-2/data/pasted_images_right")
    },
    "gidai3-3": {
        "timestamp": "2025-12-17_23.16.46",
        "csv_path": Path("/home/koki22/make_data/pool/2025-12-17_23.16.46/y1_list_wight.csv"),
        "img_dir": Path("/home/koki22/make_data/pool/gidai3-3/data/pasted_images_right")
    },
    "gidai3-4": {
        "timestamp": "2025-12-17_23.43.25",
        "csv_path": Path("/home/koki22/make_data/pool/2025-12-17_23.43.25/y1_list_wight.csv"),
        "img_dir": Path("/home/koki22/make_data/pool/gidai3-4/data/pasted_images_right")
    }
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/datasets')
def get_datasets():
    return jsonify(list(DATASETS_CONFIG.keys()))

def get_current_dataset():
    ds_name = request.args.get('dataset', 'gidai3-3') # Default to 3-3
    if ds_name not in DATASETS_CONFIG:
        return None
    return DATASETS_CONFIG[ds_name]

@app.route('/api/csv', methods=['GET', 'POST'])
def handle_csv():
    config = get_current_dataset()
    if not config:
        return jsonify({"error": "Invalid dataset"}), 400
        
    y1_list_path = config['csv_path']
    # Define bounding box output path in the same directory as y1_list_path
    bbox_path = y1_list_path.parent / "bounding_box_wight.csv"
    
    if request.method == 'GET':
        if bbox_path.exists():
            # If bbox file exists, return it
            try:
                df = pd.read_csv(bbox_path)
                return jsonify(df.where(pd.notnull(df), None).to_dict(orient='records'))
            except Exception as e:
                return jsonify([])
        elif y1_list_path.exists():
             # If no bbox file, load source y1_list and initialize columns
            try:
                df = pd.read_csv(y1_list_path)
                # Initialize bbox columns if they don't exist (they shouldn't in y1_list)
                if 'x_min' not in df.columns:
                    df['x_min'] = 0
                if 'x_max' not in df.columns:
                    df['x_max'] = 0 # Or some default width
                if 'label' not in df.columns:
                    df['label'] = 0
                return jsonify(df.where(pd.notnull(df), None).to_dict(orient='records'))
            except Exception as e:
                return jsonify([])
        else:
             # Nothing exists
            return jsonify([])
            
    elif request.method == 'POST':
        try:
            data = request.json
            if not isinstance(data, list):
                return jsonify({"error": "Invalid data format"}), 400
                
            df = pd.DataFrame(data)
            # Ensure directory exists
            bbox_path.parent.mkdir(parents=True, exist_ok=True)
            # FORCE SAVE TO bbox_path, NEVER overwrite y1_list
            df.to_csv(bbox_path, index=False)
            return jsonify({"status": "success", "file": str(bbox_path)})
        except Exception as e:
            print(f"Error saving CSV: {e}")
            return jsonify({"error": str(e)}), 500

@app.route('/api/images')
def get_images():
    config = get_current_dataset()
    if not config:
        return jsonify({"error": "Invalid dataset"}), 400
        
    img_dir = config['img_dir']
    if not img_dir.exists():
        return jsonify([])
        
    files = sorted(list(img_dir.glob("all_y*.png")), key=lambda f: int(f.stem.split('_')[1].replace('y', '')))
    
    image_list = []
    dataset_name = request.args.get('dataset', 'gidai3-3')
    
    for f in files:
        try:
            parts = f.stem.split('_')
            # filename: all_y1280_right.png => parts: ['all', 'y1280', 'right']
            y_start = int(parts[1].replace('y', ''))
            image_list.append({
                "filename": f.name,
                "y_start": y_start,
                # Serve via a route that includes dataset name
                "path": f"/images/{dataset_name}/{f.name}"
            })
        except Exception as e:
            continue
            
    return jsonify(image_list)

@app.route('/images/<dataset>/<path:filename>')
def serve_image(dataset, filename):
    if dataset not in DATASETS_CONFIG:
        return "Invalid dataset", 404
    img_dir = DATASETS_CONFIG[dataset]['img_dir']
    return send_from_directory(img_dir, filename)

if __name__ == '__main__':
    print(f"Serving Sonar Viewer on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
