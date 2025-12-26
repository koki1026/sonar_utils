from sonarlight import Sonar
import pandas as pd

sl3_path = "/home/ktr/koki/gidai3-3/Sonar_2025-12-17_23.16.46.sl3"
sl3 = Sonar(sl3_path)

print("Unique surveys:", sl3.df['survey'].unique())
print("Counts:", sl3.df['survey'].value_counts())
