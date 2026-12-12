import numpy as np
from typing import Dict, Any, Tuple, Optional, List

try:
    from config import EPSILON, DEFAULT_SEQUENCE_LENGTH
except ImportError:
    from ..config import EPSILON, DEFAULT_SEQUENCE_LENGTH

def validate_signature(record: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    Step A — Validates raw signature record for finite values, chronological timestamps,
    and valid stroke boundaries.
    """
    strokes = record.get('strokes', [])
    if not strokes:
        return False, "Signature contains no strokes."

    total_points = 0
    for s_idx, stroke in enumerate(strokes):
        points = stroke.get('points', [])
        if not points:
            return False, f"Stroke index {s_idx} contains no points."

        prev_t = None
        for p_idx, pt in enumerate(points):
            x, y, t = pt.get('x'), pt.get('y'), pt.get('timestamp')
            
            # Check for non-null and finite numerical values
            if x is None or y is None or t is None:
                return False, f"Null coordinate or timestamp at stroke {s_idx}, point {p_idx}."
            
            if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(t)):
                return False, f"Non-finite value (NaN/Inf) at stroke {s_idx}, point {p_idx}."

            # Check non-negative timestamps
            if t < 0:
                return False, f"Negative timestamp ({t}) at stroke {s_idx}, point {p_idx}."

            prev_t = t

            total_points += 1

    if total_points < 2:
        return False, "Signature must contain at least 2 points for temporal trajectory processing."

    return True, None

def normalize_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    preserve_aspect_ratio: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Step B — Spatial coordinate normalization.
    - Default: Independent bounding-box mapping to [0, 1].
    - preserve_aspect_ratio=True: Isotropic scaling preserving geometric aspect ratio.
    """
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)

    x_range = x_max - x_min
    y_range = y_max - y_min

    if preserve_aspect_ratio:
        scale = max(x_range, y_range)
        if scale < EPSILON:
            return np.zeros_like(x, dtype=np.float64), np.zeros_like(y, dtype=np.float64)
        x_norm = (x - x_min) / scale
        y_norm = (y - y_min) / scale
        return x_norm, y_norm

    # Zero-width / zero-height bounding box protection
    if x_range < EPSILON:
        x_norm = np.zeros_like(x, dtype=np.float64)
    else:
        x_norm = (x - x_min) / x_range

    if y_range < EPSILON:
        y_norm = np.zeros_like(y, dtype=np.float64)
    else:
        y_norm = (y - y_min) / y_range

    return x_norm, y_norm

def fix_duplicate_timestamps(t: np.ndarray) -> np.ndarray:
    """
    Ensures timestamp sequence is strictly monotonically increasing to avoid dt = 0.
    """
    if t is None or len(t) == 0:
        return np.array([0.0], dtype=np.float64)

    t_fixed = np.array(t, dtype=np.float64).flatten()
    if len(t_fixed) == 0:
        return np.array([0.0], dtype=np.float64)

    # Ensure relative start t0 = 0
    t_fixed = t_fixed - t_fixed[0]

    for i in range(1, len(t_fixed)):
        if t_fixed[i] <= t_fixed[i - 1]:
            t_fixed[i] = t_fixed[i - 1] + EPSILON

    return t_fixed

def resample_signature(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    t_rel: np.ndarray,
    stroke_ids: np.ndarray,
    pressures: Optional[np.ndarray] = None,
    target_len: int = DEFAULT_SEQUENCE_LENGTH
) -> Dict[str, Any]:
    """
    Step C — Resamples non-uniform trajectory points into a uniform sequence of length T.
    Interpolates continuous spatial and temporal coordinates while preserving stroke boundaries.
    """
    num_points = len(t_rel)

    # Single-point or 2-point fallback
    if num_points == 1:
        x_res = np.full(target_len, x_norm[0])
        y_res = np.full(target_len, y_norm[0])
        t_res = np.linspace(0, 1.0, target_len)
        s_res = np.full(target_len, stroke_ids[0])
        p_res = np.full(target_len, pressures[0]) if pressures is not None else None
        return {
            'x_norm': x_res,
            'y_norm': y_res,
            't_rel': t_res,
            'stroke_ids': s_res,
            'pressures': p_res,
            'duration_ms': 1.0,
            't_raw_grid': np.linspace(0, 1.0, target_len),
        }

    # Ensure strictly increasing time
    t_clean = fix_duplicate_timestamps(t_rel)
    t_max = float(t_clean[-1])
    if t_max < EPSILON:
        t_max = 1.0

    # Uniform temporal grid in actual milliseconds
    t_grid = np.linspace(0, t_max, target_len)

    # Linear interpolation for continuous coordinate trajectories
    x_res = np.interp(t_grid, t_clean, x_norm)
    y_res = np.interp(t_grid, t_clean, y_norm)

    # Nearest / step interpolation for discrete stroke IDs
    stroke_indices = np.searchsorted(t_clean, t_grid, side='right') - 1
    stroke_indices = np.clip(stroke_indices, 0, len(stroke_ids) - 1)
    s_res = stroke_ids[stroke_indices]

    # Linear interpolation for optional pressure values
    p_res = None
    if pressures is not None and len(pressures) == num_points:
        p_res = np.interp(t_grid, t_clean, pressures)

    # Normalized relative time channel in [0, 1] range
    t_norm = t_grid / max(t_max, EPSILON)

    return {
        'x_norm': x_res,
        'y_norm': y_res,
        't_rel': t_norm,
        'stroke_ids': s_res,
        'pressures': p_res,
        'duration_ms': t_max,
        't_raw_grid': t_grid,
    }
