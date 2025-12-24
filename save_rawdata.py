# 生のソナーデータ(sl3)をcsvに保存するスクリプト
from sonarlight import Sonar
from pathlib import Path
import numpy as np
import pandas as pd

date = "2025-12-17_23.43.25"
folder = "gidai3-4"

# ===== 入力 =====
sl3_path = Path(folder) / f"Sonar_{date}.sl3"

# ===== 出力ディレクトリ =====
out_dir = Path(folder) / date
out_dir.mkdir(parents=True, exist_ok=True)

# ===== Sonar 読み込み =====
sl2 = Sonar(str(sl3_path))

# ===== メタデータ =====
df_csv = sl2.df.copy().drop(["frames"], axis=1)
df_csv_path = out_dir / "sl3.csv"
df_csv.to_csv(df_csv_path, index=False)

# ===== sidescan 生データ =====
sidescan = sl2.image("sidescan")
np.savetxt(out_dir / "sidescan_rawdata.csv", sidescan, delimiter=",")

# ===== CSV 再読み込み =====
df = pd.read_csv(df_csv_path)

# ===== survey ごとに分割 =====
df_sorted = df.sort_values(by=["survey", "datetime"])

for survey_type, group in df_sorted.groupby("survey"):
    filename = out_dir / f"{survey_type}.csv"
    group.to_csv(filename, index=False)
    print(f"Saved: {filename}")
