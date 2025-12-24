from sonarlight import Sonar
import pandas as pd
from pathlib import Path

# Path to the file
sl3_path = "/home/ktr/koki/gidai3-3/Sonar_2025-12-17_23.16.46.sl3"
sl3 = Sonar(sl3_path)

print("Columns:", sl3.df.columns)
print("First 5 rows time:", sl3.df['time1'].head() if 'time1' in sl3.df.columns else "No time1")
print("First 5 rows datetime:", sl3.df['datetime'].head() if 'datetime' in sl3.df.columns else "No datetime")
