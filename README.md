# Sonar Utils

This repository contains a collection of utilities for processing sidescan sonar data, specifically focused on image extraction, list management, and data preparation for analysis.

## Tools

### Data Management
-   **`update_y1_list.py`**: Automates the creation of `y1_list.csv` (target indices) by mapping elapsed times from a survey to absolute timestamps in `sidescan.csv`.
-   **`save_rawdata.py`**: Script to save raw data from sonar logs.
-   **`make_empty_data.py`**: Generates empty/placeholder data structures.
-   **`data_splitter.py`**: Utilities for splitting data datasets.

### Image Processing
-   **`make_image_data.py`**: Processes raw sonar data into image formats, often using `y1_list.csv` to crop specific regions of interest.
-   **`extract_and_paste.py`**: Extract specific image regions and paste them onto backgrounds (likely for augmentation or visualization).
-   **`crop_bbox.py`**: Helper for cropping images based on bounding boxes.
-   **`copy_paste.py`**: Utility for image copy-paste operations.
-   **`reverse.py`**: Likely for reversing data or image orientation (e.g., port/starboard flipping).

## Usage

### Updating y1_list.csv
```bash
python3 sonar_utils/update_y1_list.py [data_folder] [initial_time]
```
Example:
```bash
python3 sonar_utils/update_y1_list.py gidai3-3 "05:16:48"
```

## Requirements
-   Python 3.x
-   pandas
-   numpy
-   opencv-python (cv2)
-   Pillow (PIL)
