
from sonarlight import Sonar
date = '2025-12-17_23.16.46'
folder = 'gidai3-3'
filename = f'./{folder}/Sonar_{date}.sl3'
sl3 = Sonar(filename)
print(dir(sl3))
print("---")
# Try iterating
print(iter(sl3))
