import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

try:
    from config import BASE_DIR
    from src.svc2004_loader import SVC2004DataLoader
    from src.preprocessing import validate_signature
    from src.features import process_raw_signature_to_sequence
    from src.dataset_splits import split_by_user
    from src.pairs import generate_verification_pairs
except ImportError:
    from config import BASE_DIR
    from svc2004_loader import SVC2004DataLoader
    from preprocessing import validate_signature
    from features import process_raw_signature_to_sequence
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def diagnose_svc2004_integrity():
    loader = SVC2004DataLoader()
    files = loader.find_svc2004_files()

    print("\n==================================================")
    print("PHASE A — DATA INTEGRITY & DIAGNOSTIC AUDIT")
    print("==================================================\n")
    print(f"Total SVC-2004 TXT files discovered: {len(files)}")

    raw_records = []
    parse_errors = []

    for f in files:
        rec = loader.parse_txt_file(f)
        if rec:
            raw_records.append(rec)
        else:
            parse_errors.append(f.name)

    print(f"Successfully Parsed Files: {len(raw_records)} / {len(files)}")
    print(f"Failed TXT Parse Files:    {len(parse_errors)}")

    valid_records = []
    invalid_records = []
    reasons = {}

    for r in raw_records:
        is_valid, err = validate_signature(r)
        if is_valid:
            valid_records.append(r)
        else:
            invalid_records.append((r['signatureId'], err))
            reasons[err] = reasons.get(err, 0) + 1

    print(f"\nSignature Validation Results (validate_signature):")
    print(f"   - Valid Signatures:   {len(valid_records)} ({len(valid_records)/len(raw_records)*100:.2f}%)")
    print(f"   - Invalid Signatures: {len(invalid_records)} ({len(invalid_records)/len(raw_records)*100:.2f}%)")

    if invalid_records:
        print("\nInvalid Reasons Breakdown:")
        for reason, count in reasons.items():
            print(f"   - '{reason}': {count} file(s)")

    # Split records by user and check partition validity
    train_recs, val_recs, test_recs = split_by_user(raw_records, train_ratio=0.6, val_ratio=0.2, seed=42)

    def audit_partition(name: str, partition_records: List[Dict[str, Any]]):
        val_count = 0
        inval_count = 0
        for r in partition_records:
            ok, _ = validate_signature(r)
            if ok:
                val_count += 1
            else:
                inval_count += 1
        print(f"   - {name} Partition: Total={len(partition_records)} | Valid={val_count} | Invalid={inval_count}")

    print("\nPartition Validity Breakdown:")
    audit_partition("Train", train_recs)
    audit_partition("Validation", val_recs)
    audit_partition("Test", test_recs)

    # Phase B & D: Pair Generation Audit
    print("\n==================================================")
    print("PHASE B & D — PAIR GENERATION & EVALUATION AUDIT")
    print("==================================================\n")

    train_pairs = generate_verification_pairs(train_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)

    print(f"Generated Pairs (before feature filtering):")
    print(f"   - Train Pairs: {len(train_pairs)}")
    print(f"   - Val Pairs:   {len(val_pairs)}")
    print(f"   - Test Pairs:  {len(test_pairs)}")

    valid_test_pairs = [p for p in test_pairs if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None]
    print(f"Test Pairs with Valid Feature Matrices: {len(valid_test_pairs)} / {len(test_pairs)}")

    if len(valid_test_pairs) < len(test_pairs):
        excluded = len(test_pairs) - len(valid_test_pairs)
        print(f"⚠️ EXPLANATION FOR EXCLUDED PAIRS: {excluded} test pairs were excluded during evaluation because one or both signature trajectories failed validation during feature sequence extraction!")

    print("\n==================================================\n")


if __name__ == '__main__':
    diagnose_svc2004_integrity()
