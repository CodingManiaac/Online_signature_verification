import numpy as np
from typing import Optional, List, Tuple


def fast_dtw_distance(
    seq1: np.ndarray,
    seq2: np.ndarray,
    window_ratio: float = 0.20,
    include_global_dynamics: bool = True
) -> float:
    """
    High-Performance Dynamic Time Warping (DTW) with Sakoe-Chiba Band Constraint
    and Multi-Channel Spatial-Kinematic Trajectory Alignment.
    
    Channels aligned:
    - x, y: spatial normalized coordinates [0, 1] (weight 1.0 each)
    - theta: heading direction in [-1, 1] (weight 0.4, circular distance)
    - velocity: log-scaled velocity normalized to ~[0, 1] (weight 0.4)
    - stroke_state: normalized stroke progression [0, 1] (weight 0.2)

    Global kinematic penalties (if include_global_dynamics=True):
    - Path length ratio: |ln(L1 / L2)|
    - Mean velocity ratio: |ln(v1 / v2)|
    
    Returns:
    - Combined trajectory distance score (float >= 0.0)
    """
    if seq1 is None or seq2 is None:
        return 1.0

    T1 = len(seq1)
    T2 = len(seq2)
    if T1 == 0 or T2 == 0:
        return 1.0

    F1 = seq1.shape[1] if seq1.ndim > 1 else 1
    F2 = seq2.shape[1] if seq2.ndim > 1 else 1

    # Extract spatial coordinates
    x1, y1 = seq1[:, 0].astype(np.float64), seq1[:, 1].astype(np.float64)
    x2, y2 = seq2[:, 0].astype(np.float64), seq2[:, 1].astype(np.float64)

    # 1. Spatial Euclidean cost matrix (T1 x T2)
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    cost_sq = dx ** 2 + dy ** 2

    # 2. Heading direction angle (channel 8) with circular wrapping
    if F1 > 8 and F2 > 8:
        th1 = seq1[:, 8].astype(np.float64)
        th2 = seq2[:, 8].astype(np.float64)
        d_th = np.abs(th1[:, None] - th2[None, :])
        d_th = np.minimum(d_th, 2.0 - d_th)  # Circular wrap on [-1, 1]
        cost_sq += 0.4 * (d_th ** 2)

    # 3. Kinematic velocity (channel 6, scaled to ~[0, 1] range)
    if F1 > 6 and F2 > 6:
        v1 = (seq1[:, 6].astype(np.float64)) / 3.0
        v2 = (seq2[:, 6].astype(np.float64)) / 3.0
        dv = v1[:, None] - v2[None, :]
        cost_sq += 0.4 * (dv ** 2)

    # 4. Physical acceleration (channel 7)
    if F1 > 7 and F2 > 7:
        a1 = seq1[:, 7].astype(np.float64)
        a2 = seq2[:, 7].astype(np.float64)
        da = a1[:, None] - a2[None, :]
        cost_sq += 0.3 * (da ** 2)

    # 5. Stroke progression (channel 9)
    if F1 > 9 and F2 > 9:
        s1 = seq1[:, 9].astype(np.float64)
        s2 = seq2[:, 9].astype(np.float64)
        ds = s1[:, None] - s2[None, :]
        cost_sq += 0.2 * (ds ** 2)

    cost = np.sqrt(cost_sq)

    # Sakoe-Chiba Warping Window constraint
    max_T = max(T1, T2)
    W = max(int(max_T * window_ratio), 10)

    # Dynamic programming table
    D = np.full((T1 + 1, T2 + 1), np.inf, dtype=np.float64)
    D[0, 0] = 0.0

    for i in range(1, T1 + 1):
        j_min = max(1, i - W)
        j_max = min(T2, i + W)
        for j in range(j_min, j_max + 1):
            c = cost[i - 1, j - 1]
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    dtw_dist = float(D[T1, T2] / (T1 + T2))

    if not include_global_dynamics:
        return dtw_dist

    # Global trajectory arc-length comparison
    L1 = float(np.sum(np.sqrt(np.diff(x1) ** 2 + np.diff(y1) ** 2)))
    L2 = float(np.sum(np.sqrt(np.diff(x2) ** 2 + np.diff(y2) ** 2)))
    ratio_L = abs(np.log((L1 + 1e-4) / (L2 + 1e-4)))

    # Global average writing velocity comparison
    if F1 > 6 and F2 > 6:
        v_mean1 = float(np.mean(seq1[:, 6]))
        v_mean2 = float(np.mean(seq2[:, 6]))
        ratio_v = abs(np.log((v_mean1 + 1e-4) / (v_mean2 + 1e-4)))
    else:
        ratio_v = 0.0

    # Total physical execution duration ratio (channel 5 = dt)
    if F1 > 5 and F2 > 5:
        T_dur1 = float(np.sum(seq1[:, 5]))
        T_dur2 = float(np.sum(seq2[:, 5]))
        ratio_dur = abs(np.log((T_dur1 + 1e-4) / (T_dur2 + 1e-4)))
    else:
        ratio_dur = 0.0

    # Total combined spatial-kinematic trajectory distance with bounded global dynamic scaling
    total_dist = dtw_dist + 0.04 * float(np.tanh(2.0 * ratio_L)) + 0.04 * float(np.tanh(2.0 * ratio_v)) + 0.06 * float(np.tanh(2.0 * ratio_dur))
    return float(total_dist)
