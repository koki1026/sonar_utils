
from sonarlight import Sonar
import datetime

# Date and folder from make_image_data.py
date = '2025-12-17_23.16.46'
folder = 'gidai3-3'
filename = f'./{folder}/Sonar_{date}.sl3'

print(f"Opening {filename}...")
sl3 = Sonar(filename)

# Inspect sidescan
sidescan = sl3.image("sidescan")
print(f"Sidescan shape: {sidescan.shape}")

# Try to find time info
# Typically sl3 object might have a way to get time
# Looking at available attributes/methods (blindly/guessing based on common patterns)
try:
    if hasattr(sl3, 'packets'):
         print(f"Packets count: {len(sl3.packets)}")
         print(f"First packet time: {sl3.packets[0].time}")
    
    # Or maybe it has track
    if hasattr(sl3, 'track'):
        print(f"Track length: {len(sl3.track)}")
        print(f"Track sample: {sl3.track[0]}")
except Exception as e:
    print(f"Error inspecting attributes: {e}")

# If sonarlight implementation is unknown, I might need to rely on the fact that
# the sidescan image rows correspond to pings.
# And usually there is a way to get time per ping.
