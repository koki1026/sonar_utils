from sonarlight import Sonar
from pathlib import Path
import pandas as pd

SL3_PATH = Path("/home/ktr/koki/gidai3-3/Sonar_2025-12-17_23.16.46.sl3")

def main():
    sl3 = Sonar(str(SL3_PATH))
    df = sl3.df
    
    # Check index around 6832
    idx = 6832
    if idx < len(df):
        ts = df['datetime'].iloc[idx]
        ts_unix = ts.timestamp()
        print(f"Timestamp at index {idx}: {ts} ({ts_unix:.3f})")
    else:
        print(f"Index {idx} out of bounds")

if __name__ == "__main__":
    main()
