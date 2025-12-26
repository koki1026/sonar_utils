from sonarlight import Sonar
from pathlib import Path

SL3_PATH = Path("/home/ktr/koki/gidai3-3/Sonar_2025-12-17_23.16.46.sl3")

def main():
    try:
        sl3 = Sonar(str(SL3_PATH))
        print(f"SL3 Loaded: {SL3_PATH}")
        print(f"DataFrame Length: {len(sl3.df)}")
        
        # Check image shape
        img = sl3.image("sidescan")
        print(f"Image Shape: {img.shape}")
        
        ratio = len(sl3.df) / img.shape[0] 
        print(f"Ratio (DF len / Image Height): {ratio}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
