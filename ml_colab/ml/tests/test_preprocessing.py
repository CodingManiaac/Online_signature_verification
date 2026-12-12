import sys
from pathlib import Path

# Add ml/ root directory to sys.path to enable src package resolution
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

import numpy as np
import pytest

try:
    from src.preprocessing import (
        validate_signature,
        normalize_coordinates,
        fix_duplicate_timestamps,
        resample_signature,
    )
    from src.features import extract_behavioral_features, process_raw_signature_to_sequence
    from src.dataset import create_user_splits
except ImportError:
    from preprocessing import (
        validate_signature,
        normalize_coordinates,
        fix_duplicate_timestamps,
        resample_signature,
    )
    from features import extract_behavioral_features, process_raw_signature_to_sequence
    from dataset import create_user_splits


@pytest.fixture
def sample_valid_raw_signature():
    return {
        "signatureId": "sig_test_001",
        "userId": "user_alpha",
        "deviceType": "mouse",
        "totalPoints": 5,
        "durationMs": 500,
        "strokes": [
            {
                "strokeId": 0,
                "startTime": 0,
                "endTime": 200,
                "points": [
                    {"x": 100, "y": 200, "timestamp": 0, "strokeId": 0},
                    {"x": 110, "y": 210, "timestamp": 100, "strokeId": 0},
                    {"x": 120, "y": 220, "timestamp": 200, "strokeId": 0},
                ],
            },
            {
                "strokeId": 1,
                "startTime": 300,
                "endTime": 500,
                "points": [
                    {"x": 150, "y": 250, "timestamp": 300, "strokeId": 1},
                    {"x": 160, "y": 260, "timestamp": 500, "strokeId": 1},
                ],
            },
        ],
    }


def test_validate_signature_valid(sample_valid_raw_signature):
    is_valid, err = validate_signature(sample_valid_raw_signature)
    assert is_valid is True
    assert err is None


def test_validate_signature_invalid():
    invalid_sig = {
        "signatureId": "sig_bad",
        "userId": "user_bad",
        "strokes": [
            {
                "strokeId": 0,
                "points": [
                    {"x": 100, "y": float('nan'), "timestamp": 0, "strokeId": 0}
                ],
            }
        ],
    }
    is_valid, err = validate_signature(invalid_sig)
    assert is_valid is False
    assert "Non-finite" in err or "Null" in err or "points" in err


def test_normalize_coordinates_standard():
    x = np.array([10.0, 20.0, 30.0, 50.0])
    y = np.array([100.0, 200.0, 150.0, 300.0])

    x_norm, y_norm = normalize_coordinates(x, y)

    assert np.min(x_norm) == 0.0
    assert np.max(x_norm) == 1.0
    assert np.min(y_norm) == 0.0
    assert np.max(y_norm) == 1.0


def test_normalize_coordinates_zero_bounding_box():
    x = np.array([50.0, 50.0, 50.0])
    y = np.array([100.0, 100.0, 100.0])

    x_norm, y_norm = normalize_coordinates(x, y)

    assert not np.isnan(x_norm).any()
    assert not np.isnan(y_norm).any()
    assert (x_norm == 0.0).all()
    assert (y_norm == 0.0).all()


def test_duplicate_timestamps():
    t = np.array([0.0, 10.0, 10.0, 20.0])
    t_fixed = fix_duplicate_timestamps(t)

    assert t_fixed[2] > t_fixed[1]
    assert np.all(np.diff(t_fixed) > 0)


def test_resample_sequence_shape(sample_valid_raw_signature):
    target_T = 100
    seq, names, meta = process_raw_signature_to_sequence(
        sample_valid_raw_signature, target_len=target_T
    )

    assert seq.shape[0] == target_T
    assert seq.shape[1] == len(names)
    assert not np.isnan(seq).any()
    assert not np.isinf(seq).any()


def test_user_splits_data_leakage_prevention():
    records = [
        {"signatureId": "sig1", "userId": "userA"},
        {"signatureId": "sig2", "userId": "userA"},
        {"signatureId": "sig3", "userId": "userB"},
        {"signatureId": "sig4", "userId": "userB"},
        {"signatureId": "sig5", "userId": "userC"},
    ]

    train, val, test = create_user_splits(records, train_ratio=0.6, val_ratio=0.2, seed=42)

    train_users = set(r["userId"] for r in train)
    val_users = set(r["userId"] for r in val)
    test_users = set(r["userId"] for r in test)

    # Verify zero overlap between user sets
    assert len(train_users.intersection(val_users)) == 0
    assert len(train_users.intersection(test_users)) == 0
    assert len(val_users.intersection(test_users)) == 0


def test_numerical_safety_and_finite_derivatives():
    # Trajectory with duplicate timestamps and non-monotonic timing jitter
    sig_with_jitter = {
        "signatureId": "sig_jitter_001",
        "userId": "user_jitter",
        "deviceType": "stylus",
        "totalPoints": 5,
        "durationMs": 100,
        "strokes": [
            {
                "strokeId": 0,
                "startTime": 0,
                "endTime": 100,
                "points": [
                    {"x": 10.0, "y": 20.0, "timestamp": 0.0, "strokeId": 0},
                    {"x": 15.0, "y": 25.0, "timestamp": 10.0, "strokeId": 0},
                    {"x": 20.0, "y": 30.0, "timestamp": 10.0, "strokeId": 0},  # Duplicate
                    {"x": 25.0, "y": 35.0, "timestamp": 8.0, "strokeId": 0},   # Regression
                    {"x": 30.0, "y": 40.0, "timestamp": 30.0, "strokeId": 0},
                ],
            }
        ],
    }

    seq, names, meta = process_raw_signature_to_sequence(sig_with_jitter, target_len=100, include_jerk=True)

    # Confirm (100, 11) shape with 11 feature channels including Jerk
    assert seq.shape == (100, 11)
    assert len(names) == 11
    assert 'jerk' in names

    # Confirm zero NaN or Inf values across all channels (including dt, velocity, acceleration, jerk)
    assert not np.isnan(seq).any()
    assert not np.isinf(seq).any()

    dt_col = seq[:, 5]
    vel_col = seq[:, 6]
    acc_col = seq[:, 7]
    jerk_col = seq[:, 8]

    # Confirm all time steps dt > 0
    assert (dt_col > 0).all()
    # Confirm finite bounded velocity, acceleration, and jerk
    assert (vel_col >= 0.0).all()
    assert np.isfinite(vel_col).all()
    assert np.isfinite(acc_col).all()
    assert np.isfinite(jerk_col).all()
    assert jerk_col[0] == 0.0  # Boundary condition check


def test_exp5_repair_verification(sample_valid_raw_signature):
    # 1. Test 10-channel default (backward compatibility for Exp 1-4)
    seq_10, names_10, _ = process_raw_signature_to_sequence(sample_valid_raw_signature, include_jerk=False)
    assert seq_10.shape == (100, 10)
    assert len(names_10) == 10
    assert 'jerk' not in names_10

    # 2. Test 11-channel explicitly for Exp 5
    seq_11, names_11, _ = process_raw_signature_to_sequence(sample_valid_raw_signature, include_jerk=True)
    assert seq_11.shape == (100, 11)
    assert len(names_11) == 11
    assert 'jerk' in names_11

    # 3. Test fix_duplicate_timestamps with empty / edge-case inputs
    assert len(fix_duplicate_timestamps(None)) == 1
    assert len(fix_duplicate_timestamps([])) == 1
    assert len(fix_duplicate_timestamps(np.array([]))) == 1


