import numpy as np
import pandas as pd

def wrap_to_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi

def mad_filter_xy(P: np.ndarray, k: float = 4.5) -> np.ndarray:
    """
    Robust filter by MAD in x and y independently.
    P: (N,2)
    return mask (N,)
    """
    med = np.median(P, axis=0)
    abs_dev = np.abs(P - med)
    mad = np.median(abs_dev, axis=0) + 1e-12
    z = abs_dev / (1.4826 * mad)  # robust z-score
    mask = (z[:, 0] < k) & (z[:, 1] < k)
    return mask

def estimate_from_csv(
    csv_path: str,
    r_range=(0.5, 10.0),     # ヒスト探索範囲（環境に応じて調整）
    r_bins=120,
    a_bins=180,
    gate_dr=0.35,            # 反射板の距離ゲート幅 [m]
    gate_da=np.deg2rad(12),  # 反射板の角度ゲート幅 [rad]
    per_frame_min_points=6,  # そのフレームで反射板点がこれ未満なら捨てる
):
    df = pd.read_csv(csv_path)

    # 1) 極座標
    x = df["x"].to_numpy()
    y = df["y"].to_numpy()
    r = np.hypot(x, y)
    a = np.arctan2(y, x)

    # 2) 反射板クラスタ探索（r×angle 2Dヒストで最大密度ビンを探す）
    m = (r >= r_range[0]) & (r <= r_range[1])
    r_m = r[m]
    a_m = a[m]

    # サンプルして高速化（巨大CSV対策）
    if r_m.size > 400_000:
        idx = np.random.RandomState(0).choice(r_m.size, size=400_000, replace=False)
        r_s = r_m[idx]
        a_s = a_m[idx]
    else:
        r_s = r_m
        a_s = a_m

    H, r_edges, a_edges = np.histogram2d(
        r_s, a_s,
        bins=[r_bins, a_bins],
        range=[[r_range[0], r_range[1]], [-np.pi, np.pi]]
    )
    ir, ia = np.unravel_index(np.argmax(H), H.shape)
    r0 = 0.5 * (r_edges[ir] + r_edges[ir + 1])
    a0 = 0.5 * (a_edges[ia] + a_edges[ia + 1])

    # 3) ゲートして反射板候補点を抽出
    da = wrap_to_pi(a - a0)
    keep = (np.abs(r - r0) < gate_dr) & (np.abs(da) < gate_da)
    dfk = df.loc[keep, ["frame_id", "x", "y"]].copy()

    # 4) フレームごと代表点（median）
    #    反射板点が少ないフレームは除外
    counts = dfk.groupby("frame_id").size()
    good_frames = counts[counts >= per_frame_min_points].index
    dfk = dfk[dfk["frame_id"].isin(good_frames)]

    cent = dfk.groupby("frame_id")[["x", "y"]].median().to_numpy()

    # 5) “時折飛ぶ” をMADで除去
    mask = mad_filter_xy(cent, k=4.5)
    cent_f = cent[mask]
    if cent_f.shape[0] < 10:
        raise RuntimeError("反射板クラスタが十分に取れていません。gate_dr/gate_da や r_range を調整してください。")

    # 最終的な反射板のLiDAR座標（中央値）
    pL = np.median(cent_f, axis=0)  # [xL, yL]

    # 6) LiDAR姿勢推定
    # 「回転後に反射板が x=0, y<0（負y軸上）へ来る」ようにヨー角 theta を決める
    # x' = cosθ*x - sinθ*y = 0 を満たす解の一つ: θ0 = atan2(x, y)
    theta0 = np.arctan2(pL[0], pL[1])
    # このとき y' は +r になりがちなので、負yにしたければ π 足す
    theta = theta0 + np.pi

    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s],
                  [s,  c]])

    # 反射板座標系を「反射板が原点(0,0)」と定義すると、
    #   0 = R*pL + t  => t = -R*pL
    # ここで t が “反射板座標系での LiDAR 位置”
    t = -R @ pL

    return {
        "r0_hist": float(r0),
        "a0_hist_rad": float(a0),
        "a0_hist_deg": float(np.rad2deg(a0)),
        "reflector_in_lidar_xy": (float(pL[0]), float(pL[1])),
        "yaw_rad": float(wrap_to_pi(np.array([theta]))[0]),
        "yaw_deg": float(np.rad2deg(wrap_to_pi(np.array([theta]))[0])),
        "lidar_position_in_reflector_frame_xy": (float(t[0]), float(t[1])),
        "used_frames": int(cent_f.shape[0]),
    }

if __name__ == "__main__":
    result = estimate_from_csv("scan_points.csv")
    print("=== Estimation Result ===")
    for k, v in result.items():
        print(f"{k}: {v}")