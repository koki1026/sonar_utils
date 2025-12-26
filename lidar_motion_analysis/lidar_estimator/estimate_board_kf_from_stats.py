#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def kalman_cv(times, z, sigma_a=0.8, sigma_z=0.03):
    """
    Constant-velocity Kalman filter
      state: [d, v]
      measurement: d
    """
    times = np.asarray(times, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    N = len(z)

    x = np.array([z[0], 0.0], dtype=np.float64)
    P = np.diag([0.2**2, 1.0**2]).astype(np.float64)

    H = np.array([[1.0, 0.0]], dtype=np.float64)
    R = np.array([[sigma_z**2]], dtype=np.float64)

    xs = np.zeros((N, 2), dtype=np.float64)

    for k in range(N):
        if k == 0:
            xs[k] = x
            continue

        dt = max(times[k] - times[k - 1], 1e-3)
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)

        q = sigma_a**2
        Q = q * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]], dtype=np.float64)

        # predict
        x = F @ x
        P = F @ P @ F.T + Q

        # update
        y = z[k] - (H @ x)[0]
        S = (H @ P @ H.T)[0, 0] + R[0, 0]
        K = (P @ H.T).ravel() / S
        x = x + K * y
        P = (np.eye(2) - np.outer(K, H)) @ P

        xs[k] = x

    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats_csv", required=True, help="per_frame_stats.csv")
    ap.add_argument("--out_csv", default="board_kf.csv")

    # gating
    ap.add_argument("--abs_x_gate", type=float, default=0.15, help="|x_med - x_center| <= gate")
    ap.add_argument("--x_std_gate", type=float, default=0.12, help="x_std <= gate")
    ap.add_argument("--n_gate", type=int, default=125, help="n_roi >= gate")

    # kalman
    ap.add_argument("--sigma_a", type=float, default=0.8, help="process accel noise [m/s^2]")
    ap.add_argument("--sigma_z", type=float, default=0.03, help="measurement noise [m]")

    args = ap.parse_args()

    df = pd.read_csv(args.stats_csv)

    # board is always y < 0
    df = df[df["y_med"] < 0.0].copy()

    # estimate x_center from "good" frames (top 20% by n_roi)
    q80 = df["n_roi"].quantile(0.8)
    x_center = float(df.loc[df["n_roi"] >= q80, "x_med"].median())

    mask = (
        (df["n_roi"] >= args.n_gate)
        & (np.abs(df["x_med"] - x_center) <= args.abs_x_gate)
        & (df["x_std"] <= args.x_std_gate)
    )
    meas = df.loc[mask, ["frame_id", "time_sec", "n_roi", "x_med", "x_std", "y_med"]].copy()
    if len(meas) < 5:
        raise SystemExit("Too few measurements. Relax gates (n_gate/abs_x_gate/x_std_gate).")

    # signed distance -> positive
    meas["d_meas"] = -meas["y_med"]

    times = meas["time_sec"].to_numpy()
    z = meas["d_meas"].to_numpy()

    xs = kalman_cv(times, z, sigma_a=args.sigma_a, sigma_z=args.sigma_z)
    meas["d_kf"] = xs[:, 0]
    meas["v_kf"] = xs[:, 1]
    meas["x_center_used"] = x_center

    out = Path(args.out_csv)
    meas.to_csv(out, index=False)
    print(f"Saved: {out} (meas_frames={len(meas)})")
    print(f"x_center ≈ {x_center:.6f} m")


if __name__ == "__main__":
    main()