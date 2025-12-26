import numpy as np

def laserscan_to_xy(scan):
    """
    Convert LaserScan msg to (N, 2) XY array.
    """
    ranges = np.asarray(scan.ranges, dtype=np.float32)
    finite = np.isfinite(ranges)
    in_range = (ranges >= scan.range_min) & (ranges <= scan.range_max)
    mask = finite & in_range

    if not np.any(mask):
        return np.empty((0, 2), dtype=np.float32)

    idx = np.nonzero(mask)[0].astype(np.float32)
    angles = scan.angle_min + idx * scan.angle_increment
    r = ranges[mask]

    x = r * np.cos(angles)
    y = r * np.sin(angles)
    return np.stack([x, y], axis=1)

def cluster_1d_by_y(xy: np.ndarray, eps_y: float = 0.08, min_pts: int = 6):
    """
    Simple clustering by sorting by Y and checking neighbors.
    Useful for extracting board-like objects aligned roughly with X-axis.
    """
    if xy.shape[0] == 0:
        return []

    order = np.argsort(xy[:, 1])
    pts = xy[order]

    clusters = []
    start = 0
    for i in range(1, len(pts)):
        if abs(pts[i, 1] - pts[i - 1, 1]) > eps_y:
            c = pts[start:i]
            if len(c) >= min_pts:
                clusters.append(c)
            start = i
    c = pts[start:]
    if len(c) >= min_pts:
        clusters.append(c)

    return clusters

def pick_board_cluster(clusters, prev_pos=None, gate=0.5):
    """
    Select the most 'board-like' cluster.
    prev_pos: (x, y) tuple or array of previous best position.
    gate: max distance jump allowed.
    """
    if not clusters:
        return None, None

    best_idx = None
    best_score = -1e18
    best_centroid = None

    for i, c in enumerate(clusters):
        # Calculate centroid
        centroid = np.median(c, axis=0) # [x, y]
        x_med, y_med = centroid[0], centroid[1]
        
        dist_from_origin = np.linalg.norm(centroid)
        x_std = np.std(c[:, 0])
        n = len(c)

        # Gating with previous position (2D distance)
        if prev_pos is not None:
            prev_dist = np.linalg.norm(centroid - prev_pos)
            if prev_dist > gate:
                continue

        # Score criterion (prefer more points, closer to y-axis, less spread in x if board is vertical?
        # Note: Original code had -20 * abs(x_med), meaning it prefers objects at x=0.
        # This assumes the board is near x=0 line.
        score = (
            + 1.0 * n
            - 20.0 * abs(x_med) 
            - 5.0 * x_std
        )

        if score > best_score:
            best_score = score
            best_idx = i
            best_centroid = centroid

    if best_idx is None:
        return None, None
    
    return clusters[best_idx], best_centroid
