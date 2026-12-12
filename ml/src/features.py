import numpy as np
from typing import Dict, Any, Tuple, Optional, List

try:
    from config import EPSILON, DEFAULT_SEQUENCE_LENGTH, FEATURE_NAMES_10, FEATURE_NAMES_11, FEATURE_NAMES_STANDARD, FEATURE_NAMES_WITH_PRESSURE
except ImportError:
    from ..config import EPSILON, DEFAULT_SEQUENCE_LENGTH, FEATURE_NAMES_10, FEATURE_NAMES_11, FEATURE_NAMES_STANDARD, FEATURE_NAMES_WITH_PRESSURE

try:
    from .preprocessing import validate_signature, normalize_coordinates, resample_signature
except ImportError:
    from preprocessing import validate_signature, normalize_coordinates, resample_signature


def extract_behavioral_features(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    t_rel: np.ndarray,
    stroke_ids: np.ndarray,
    pressures: Optional[np.ndarray] = None,
    include_jerk: bool = False,
    duration_ms: Optional[float] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Step D — Extracts behavioral dynamic features from resampled spatial-temporal trajectory.
    Computes true physical velocities and bounded kinematic features.
    """
    T = len(x_norm)

    # 1. Spatial & Temporal Deltas
    dx = np.zeros(T, dtype=np.float64)
    dy = np.zeros(T, dtype=np.float64)
    dt = np.zeros(T, dtype=np.float64)

    dx[1:] = x_norm[1:] - x_norm[:-1]
    dy[1:] = y_norm[1:] - y_norm[:-1]

    # Compute physical time delta in seconds
    if duration_ms is not None and duration_ms > 0:
        dt_step_sec = (duration_ms / 1000.0) / max(T - 1, 1)
    else:
        dt_step_sec = 1.0 / max(T - 1, 1)

    dt_safe = max(dt_step_sec, EPSILON)
    dt[:] = dt_safe

    # 2. Derived Real Physical Velocity
    distance = np.sqrt(dx**2 + dy**2)
    raw_velocity = distance / dt_safe
    # Log-scaled velocity: non-negative, smooth, compresses extreme spikes
    velocity = np.log1p(raw_velocity)

    # 3. Derived Real Physical Acceleration
    dv = np.zeros(T, dtype=np.float64)
    dv[1:] = velocity[1:] - velocity[:-1]
    raw_acc = dv / dt_safe
    # Tanh-scaled acceleration: bounded in [-1, 1] range
    acceleration = np.tanh(raw_acc / 50.0)

    # 4. Derived Heading Direction Angle in [-1, 1] range (angle / pi)
    direction = np.arctan2(dy, dx) / np.pi

    # 5. Stroke State Signal (normalized stroke progress)
    max_stroke = max(float(np.max(stroke_ids)), 1.0)
    stroke_state = stroke_ids.astype(np.float64) / max_stroke

    # 6. Assemble Feature Matrix (T x F)
    feature_channels = [
        x_norm,
        y_norm,
        t_rel,
        dx,
        dy,
        dt,
        velocity,
        acceleration,
    ]

    feature_names = list(FEATURE_NAMES_10)

    if include_jerk:
        # Derived Jerk scaled smoothly to [-1, 1]
        da = np.zeros(T, dtype=np.float64)
        da[1:] = acceleration[1:] - acceleration[:-1]
        raw_jerk = da / dt_safe
        scaled_jerk = np.tanh(raw_jerk / 5000.0)
        scaled_jerk[0] = 0.0  # Boundary condition
        feature_channels.append(scaled_jerk)
        feature_names = list(FEATURE_NAMES_11)

    feature_channels.extend([direction, stroke_state])

    # Optional Pressure Feature inclusion
    if pressures is not None and len(pressures) == T:
        feature_channels.append(pressures)
        feature_names.append('pressure')

    feature_matrix = np.column_stack(feature_channels)

    # Clean any accidental NaN or Inf values for 100% numerical safety
    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    return feature_matrix, feature_names


def process_raw_signature_to_sequence(
    raw_record: Dict[str, Any],
    target_len: int = DEFAULT_SEQUENCE_LENGTH,
    include_jerk: bool = False
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """
    End-to-end processing function: Converts a raw signature JSON record into
    a clean ML-ready feature sequence matrix (T x F) + metadata.
    """
    is_valid, err_msg = validate_signature(raw_record)
    if not is_valid:
        raise ValueError(f"Signature validation failed for ID '{raw_record.get('signatureId', 'unknown')}': {err_msg}")

    # Extract raw trajectory arrays
    raw_x = []
    raw_y = []
    raw_t = []
    stroke_ids = []
    pressures = []
    has_hardware_pressure = True

    t0 = None
    for stroke in raw_record['strokes']:
        s_id = stroke['strokeId']
        for pt in stroke['points']:
            if t0 is None:
                t0 = pt['timestamp']

            raw_x.append(pt['x'])
            raw_y.append(pt['y'])
            raw_t.append(pt['timestamp'] - t0)
            stroke_ids.append(s_id)

            if 'pressure' in pt and pt['pressure'] is not None:
                pressures.append(pt['pressure'])
            else:
                has_hardware_pressure = False

    x_arr = np.array(raw_x, dtype=np.float64)
    y_arr = np.array(raw_y, dtype=np.float64)
    t_arr = np.array(raw_t, dtype=np.float64)
    s_arr = np.array(stroke_ids, dtype=np.int32)
    p_arr = np.array(pressures, dtype=np.float64) if (has_hardware_pressure and len(pressures) == len(raw_x)) else None

    # Step B: Normalize coordinates (preserving aspect ratio)
    x_norm, y_norm = normalize_coordinates(x_arr, y_arr, preserve_aspect_ratio=True)

    # Step C: Resample to target sequence length T
    resampled = resample_signature(
        x_norm=x_norm,
        y_norm=y_norm,
        t_rel=t_arr,
        stroke_ids=s_arr,
        pressures=p_arr,
        target_len=target_len
    )

    duration_ms = raw_record.get('durationMs') or resampled.get('duration_ms', 1000.0)

    # Step D: Extract behavioral dynamic feature matrix (T x F)
    feature_matrix, feature_names = extract_behavioral_features(
        x_norm=resampled['x_norm'],
        y_norm=resampled['y_norm'],
        t_rel=resampled['t_rel'],
        stroke_ids=resampled['stroke_ids'],
        pressures=resampled['pressures'],
        include_jerk=include_jerk,
        duration_ms=duration_ms
    )

    metadata = {
        'signatureId': raw_record['signatureId'],
        'userId': raw_record['userId'],
        'deviceType': raw_record['deviceType'],
        'totalPoints': raw_record['totalPoints'],
        'durationMs': duration_ms,
        'createdTimestamp': raw_record.get('createdTimestamp'),
        'hasHardwarePressure': has_hardware_pressure,
        'sequenceLength': target_len,
        'featureCount': feature_matrix.shape[1],
    }

    return feature_matrix, feature_names, metadata
