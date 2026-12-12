import sys
import argparse
import numpy as np
from typing import List, Dict, Any

try:
    from config import DEFAULT_SEQUENCE_LENGTH
except ImportError:
    from ..config import DEFAULT_SEQUENCE_LENGTH

try:
    from .data_loader import SignatureDataLoader
    from .svc2004_loader import SVC2004DataLoader
    from .features import process_raw_signature_to_sequence
    from .manifest import ResearchManifest
except ImportError:
    from data_loader import SignatureDataLoader
    from svc2004_loader import SVC2004DataLoader
    from features import process_raw_signature_to_sequence
    from manifest import ResearchManifest

def inspect_dataset(records: List[Dict[str, Any]], target_len: int = DEFAULT_SEQUENCE_LENGTH):
    """
    CLI inspection tool reporting empirical dataset statistics and preprocessing validation results.
    Extended for Phase 4 research dataset audit and collection metrics.
    """
    print("\n==================================================")
    print("ONLINE SIGNATURE DATASET INSPECTION REPORT")
    print("==================================================\n")

    total_records = len(records)
    print(f"Total Raw Signature Documents Found: {total_records}")

    if total_records == 0:
        print("No signature records available to inspect.")
        print("==================================================\n")
        return

    # Phase 4 Research Manifest Audit
    manifest = ResearchManifest.from_records(records)
    audit_report = manifest.audit()

    print("\n1. RESEARCH DATASET AUDIT:")
    print(f"   - Total Signatures:             {audit_report['total_signatures']}")
    print(f"   - Unique Actual Signers:        {audit_report['unique_signers']}")
    print(f"   - Unique Claimed Identities:   {audit_report['unique_claimed_identities']}")
    print(f"   - Genuine Signature Count:      {audit_report['genuine_count']}")
    print(f"   - Forged Signature Count:       {audit_report['forged_count']}")
    print(f"     ├── Random Forgeries:         {audit_report['random_forgery_count']}")
    print(f"     └── Skilled Forgeries:        {audit_report['skilled_forgery_count']}")
    print(f"   - Missing Labels / Empty IDs:  {audit_report['missing_labels']}")
    print(f"   - Duplicate Signature IDs:     {len(audit_report['duplicate_ids'])}")

    print("\n2. COLLECTION SESSION DISTRIBUTION:")
    for sess, count in audit_report['session_distribution'].items():
        print(f"   - {sess}: {count} signature(s)")

    print("\n3. INPUT DEVICE DISTRIBUTION:")
    for dev, count in audit_report['device_distribution'].items():
        print(f"   - {dev.capitalize()}: {count} signature(s)")

    print("\n4. SIGNATURES PER CLAIMED USER:")
    user_item_sample = list(audit_report['signatures_per_user'].items())[:10]
    for uid, count in user_item_sample:
        print(f"   - User '{uid}': {count} signature(s)")
    if len(audit_report['signatures_per_user']) > 10:
        print(f"   - ... (Total {len(audit_report['signatures_per_user'])} users)")

    valid_signatures = []
    invalid_signatures = []
    point_counts = []
    durations = []
    stroke_counts = []
    pressure_counts = 0

    for idx, r in enumerate(records):
        try:
            seq, feature_names, meta = process_raw_signature_to_sequence(r, target_len=target_len)
            valid_signatures.append((seq, feature_names, meta))

            point_counts.append(meta['totalPoints'])
            durations.append(meta['durationMs'])
            stroke_counts.append(len(r.get('strokes', [])))

            if meta['hasHardwarePressure']:
                pressure_counts += 1

        except Exception as e:
            invalid_signatures.append((r.get('signatureId', f'record_{idx}'), str(e)))

    print(f"\n5. PREPROCESSING & TRAJECTORY AUDIT:")
    print(f"   - Valid Processed Signatures:   {len(valid_signatures)} ({len(valid_signatures)/total_records*100:.1f}%)")
    print(f"   - Invalid / Rejected Records:   {len(invalid_signatures)}")

    if invalid_signatures:
        print("\n   Invalid Record Reasons:")
        for sig_id, err in invalid_signatures[:5]:
            print(f"     - ID '{sig_id}': {err}")

    if valid_signatures:
        print(f"\n6. TRAJECTORY POINT & DURATION STATS:")
        print(f"   - Min/Max Points:              {np.min(point_counts)} / {np.max(point_counts)}")
        print(f"   - Mean Points:                 {np.mean(point_counts):.1f} ± {np.std(point_counts):.1f}")
        print(f"   - Min/Max Duration:            {np.min(durations)/1000:.2f}s / {np.max(durations)/1000:.2f}s")
        print(f"   - Mean Duration:               {np.mean(durations)/1000:.2f}s ({np.mean(durations):.1f}ms)")
        print(f"   - Stylus Pressure Recorded:    {pressure_counts} signature(s)")

        sample_seq, sample_names, _ = valid_signatures[0]
        T, F = sample_seq.shape
        print(f"\n7. ML FEATURE MATRIX SHAPE:")
        print(f"   - Sequence Matrix Dimensions:  {T} x {F}")
        print(f"   - Feature Channels Order:")
        for f_idx, fname in enumerate(sample_names):
            print(f"     Feature {f_idx} → {fname}")

    if audit_report['leakage_warnings']:
        print("\n8. DATA INTEGRITY & LEAKAGE WARNINGS:")
        for warn in audit_report['leakage_warnings']:
            print(f"   ⚠️  {warn}")

    print("\n==================================================\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Inspect Online Signature Dataset")
    parser.add_argument('--local', action='store_true', help="Load signatures from local data/raw directory instead of MongoDB Atlas")
    parser.add_argument('--svc2004', action='store_true', help="Load SVC-2004 Task 1 dataset from data/external/svc2004/")
    args = parser.parse_args()

    records = []

    if args.svc2004:
        svc_loader = SVC2004DataLoader()
        records = svc_loader.load_dataset()
    elif args.local:
        loader = SignatureDataLoader()
        records = loader.load_from_local_json()
    else:
        loader = SignatureDataLoader()
        try:
            records = loader.load_from_mongodb()
        except Exception as e:
            print(f"MongoDB connection notice: {e}")
            print("Attempting to load fallback local signatures from data/raw/...")
            records = loader.load_from_local_json()

    inspect_dataset(records)


