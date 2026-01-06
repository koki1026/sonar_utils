
from sonarlight import Sonar
# Removed path_config import

DATE = '2025-12-17_23.16.46'
FOLDER = 'gidai3-3'
SL3_FILENAME = f'/home/koki22/make_data/sonar_utils/{FOLDER}/Sonar_{DATE}.sl3'

try:
    sl3 = Sonar(SL3_FILENAME)
    sidescan = sl3.image("sidescan")
    print(f"Sidescan Shape: {sidescan.shape}")
    print(f"Total rows (scans): {sidescan.shape[0]}")
except Exception as e:
    print(f"Error: {e}")
