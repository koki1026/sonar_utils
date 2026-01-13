import pandas as pd
from pathlib import Path

BASE_POOL = Path("/home/koki22/make_data/pool")
OUTPUT_DIR = Path("/home/koki22/make_data/dataset_prep")
OUTPUT_FILE = OUTPUT_DIR / "master_background_list.csv"

# Mapping: Dataset ID -> CSV Directory Timestamp
DATASET_MAP = {
    1: "2025-12-17_22.12.15", # gidai3-1
    2: "2025-12-17_22.52.22", # gidai3-2
    3: "2025-12-17_23.16.46", # gidai3-3
    4: "2025-12-17_23.43.25"  # gidai3-4
}

def merge_lists():
    all_dfs = []
    
    for ds_id, timestamp in DATASET_MAP.items():
        csv_path = BASE_POOL / timestamp / "background_list.csv"
        print(f"Checking {csv_path}...")
        
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if df.empty:
                     print(f"  Empty CSV for ID {ds_id}")
                     continue
                     
                # Add source_id column
                df['dataset_source'] = ds_id
                
                all_dfs.append(df)
                print(f"  Loaded {len(df)} rows for ID {ds_id}")
            except Exception as e:
                print(f"  Error reading {csv_path}: {e}")
        else:
            print(f"  File not found: {csv_path}")

    if all_dfs:
        master_df = pd.concat(all_dfs, ignore_index=True)
        # Reorder columns to put dataset_source first? Or just ensure it exists.
        cols = ['dataset_source'] + [c for c in master_df.columns if c != 'dataset_source']
        master_df = master_df[cols]
        
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        master_df.to_csv(OUTPUT_FILE, index=False)
        print(f"Saved master list to {OUTPUT_FILE}")
        print(master_df.head())
    else:
        print("No data found to merge.")

if __name__ == "__main__":
    merge_lists()
