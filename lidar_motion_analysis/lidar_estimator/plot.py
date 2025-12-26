import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("board_kf.csv")
t = df["time_sec"] - df["time_sec"].iloc[0]

plt.figure()
plt.plot(t, df["d_meas"], ".", alpha=0.3, label="d_meas")
plt.plot(t, df["d_kf"], "-", label="d_kf")
plt.xlabel("time [s]")
plt.ylabel("distance [m]")
plt.grid()
plt.legend()
plt.show()

plt.figure()
plt.plot(t, df["v_kf"], label="v_kf")
plt.xlabel("time [s]")
plt.ylabel("velocity [m/s]")
plt.grid()
plt.legend()
plt.show()