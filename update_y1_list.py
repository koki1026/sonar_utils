
import os
import argparse
import pandas as pd
from datetime import datetime, timedelta
import glob

def find_file(directory, filename):
    for root, dirs, files in os.walk(directory):
        if filename in files:
            return os.path.join(root, filename)
    return None

def parse_time(time_str):
    parts = list(map(int, time_str.split(':')))
    if len(parts) == 3:
        return timedelta(hours=parts[0], minutes=parts[1], seconds=parts[2])
    elif len(parts) == 2:
        return timedelta(minutes=parts[0], seconds=parts[1])
    else:
        raise ValueError(f"Invalid time format: {time_str}")

def get_base_datetime(sidescan_df, initial_time_str):
    # Assume the date is the same as the first entry in sidescan.csv
    first_dt_str = str(sidescan_df['datetime'].iloc[0])
    # Handle different possible datetime formats if necessary, but pd.to_datetime usually handles it
    first_dt = pd.to_datetime(first_dt_str)
    base_date = first_dt.date()
    
    initial_time_parts = list(map(int, initial_time_str.split(':')))
    initial_time = datetime.combine(base_date, datetime.min.time()) + timedelta(hours=initial_time_parts[0], minutes=initial_time_parts[1], seconds=initial_time_parts[2])
    
    return initial_time

def find_nearest_index(sidescan_df, target_dt):
    # Calculate absolute difference
    time_diff = (sidescan_df['datetime'] - target_dt).abs()
    return time_diff.idxmin() # Returns index of minimum value

def main():
    parser = argparse.ArgumentParser(description='Update y1_list.csv based on elapsed times.')
    parser.add_argument('folder_path', type=str, help='Path to the target folder (e.g., gidai3-3)')
    parser.add_argument('initial_time', type=str, help='inital time (HH:MM:SS)')
    
    args = parser.parse_args()
    
    folder_path = args.folder_path
    initial_time_str = args.initial_time
    
    print(f"Processing folder: {folder_path}")
    print(f"Initial Time: {initial_time_str}")
    
    # 1. Find sidescan.csv
    sidescan_path = find_file(folder_path, 'sidescan.csv')
    if not sidescan_path:
        print("Error: sidescan.csv not found in the directory tree.")
        return

    print(f"Found sidescan.csv at: {sidescan_path}")
    
    # 2. Read time_y1_list.csv (or .txt)
    time_list_path = os.path.join(folder_path, 'time_y1_list.csv')
    if not os.path.exists(time_list_path):
         # Try .txt
        time_list_path = os.path.join(folder_path, 'time_y1_list.txt')
        if not os.path.exists(time_list_path):
            print(f"Error: time_y1_list.csv or .txt not found in {folder_path}")
            return

    print(f"Reading elapsed times from: {time_list_path}")
    try:
        # Expected format: start_time,stop_time,side
        time_df = pd.read_csv(time_list_path)
    except Exception as e:
        print(f"Error reading time_y1_list: {e}")
        return

    # 3. Load sidescan.csv
    print("Loading sidescan.csv...")
    try:
        sidescan_df = pd.read_csv(sidescan_path)
        sidescan_df['datetime'] = pd.to_datetime(sidescan_df['datetime'])
    except Exception as e:
        print(f"Error reading sidescan.csv: {e}")
        return

    # 4. Calculate indices
    base_dt = get_base_datetime(sidescan_df, initial_time_str)
    print(f"Base Datetime calculated as: {base_dt}")
    
    y1_data = []
    
    for index, row in time_df.iterrows():
        try:
            start_delta = parse_time(str(row['start_time']))
            stop_delta = parse_time(str(row['stop_time']))
            side = row['side']
            
            start_dt = base_dt + start_delta
            stop_dt = base_dt + stop_delta
            
            # Find nearest indices
            # Note: idxmin returns the pandas index. If the dataframe index is 0..N, it corresponds to row number (0-indexed).
            # If the original file has 'id', we might want to check if the user wants row number or id. 
            # Looking at previous y1_list.csv: 'id,y_start,y_stop,side' -> '1,3513,3703,right'
            # Those look like row indices (or 'bottom_index' maybe? but user said "array number").
            # Let's assume dataframe index (row number) for now as it's standard for "array index".
            
            start_idx = find_nearest_index(sidescan_df, start_dt)
            stop_idx = find_nearest_index(sidescan_df, stop_dt)
            
            y1_data.append({
                'id': index + 1,
                'y_start': start_idx,
                'y_stop': stop_idx,
                'width': stop_idx - start_idx,
                'side': side
            })
            
        except Exception as e:
            print(f"Error processing row {index}: {row} - {e}")
            continue

    # 5. Generate and save y1_list.csv (and y1_list_width.csv)
    if not y1_data:
        print("No valid data generated.")
        return
        
    y1_df = pd.DataFrame(y1_data)
    output_path = os.path.join(folder_path, 'y1_list_width.csv')
    
    y1_df.to_csv(output_path, index=False)
    print(f"Successfully created {output_path}")
    print(y1_df)

if __name__ == "__main__":
    main()
