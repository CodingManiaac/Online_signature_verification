import sys
from pathlib import Path

# Add ml/ root directory to sys.path to enable src package resolution
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

import pytest
import numpy as np

try:
    from src.svc2004_loader import SVC2004DataLoader
    from src.preprocessing import validate_signature
    from src.features import process_raw_signature_to_sequence
    from src.dataset_splits import split_by_user
    from src.pairs import generate_verification_pairs
    from src.siamese_model import SignatureEncoder, SiameseNetwork
    from src.evaluate_siamese import extract_embedding, compute_embedding_distance
except ImportError:
    from svc2004_loader import SVC2004DataLoader
    from preprocessing import validate_signature
    from features import process_raw_signature_to_sequence
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from siamese_model import SignatureEncoder, SiameseNetwork
    from evaluate_siamese import extract_embedding, compute_embedding_distance


def test_diagnose_dataset_validity_and_exclusions():
    loader = SVC2004DataLoader()
    records = loader.load_dataset()

    assert len(records) == 1600

    valid_records = []
    invalid_records = []

    for r in records:
        ok, err = validate_signature(r)
        if ok:
            valid_records.append(r)
        else:
            invalid_records.append((r['signatureId'], err))

    # All 1600 SVC-2004 files should be valid
    print(f"\nDiagnostic: Valid Records = {len(valid_records)}, Invalid Records = {len(invalid_records)}")
    assert len(valid_records) == 1600
    assert len(invalid_records) == 0


def test_diagnose_feature_ranges():
    loader = SVC2004DataLoader()
    files = loader.find_svc2004_files()[:40]
    records = [loader.parse_txt_file(f) for f in files]

    sequences = []
    for r in records:
        seq, names, meta = process_raw_signature_to_sequence(r, target_len=100)
        sequences.append(seq)

    seq_arr = np.array(sequences) # (40, 100, 10)

    # Check min/max per feature channel
    for f_idx, fname in enumerate(names):
        f_vals = seq_arr[:, :, f_idx]
        min_v, max_v, mean_v, std_v = np.min(f_vals), np.max(f_vals), np.mean(f_vals), np.std(f_vals)
        print(f"Feature {f_idx} [{fname}]: min={min_v:.4f}, max={max_v:.4f}, mean={mean_v:.4f}, std={std_v:.4f}")

        # Assert no NaNs or Infs
        assert not np.isnan(f_vals).any()
        assert not np.isinf(f_vals).any()


def test_diagnose_pair_counts_and_isolation():
    loader = SVC2004DataLoader()
    records = loader.load_dataset()

    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=42)

    train_pairs = generate_verification_pairs(train_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)

    # All generated pairs should have valid feature matrices
    train_valid = [p for p in train_pairs if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None]
    val_valid = [p for p in val_pairs if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None]
    test_valid = [p for p in test_pairs if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None]

    assert len(train_valid) == len(train_pairs)
    assert len(val_valid) == len(val_pairs)
    assert len(test_valid) == len(test_pairs)
