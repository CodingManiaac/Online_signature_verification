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
    from src.manifest import ResearchMetadata, ResearchManifest
    from src.dataset_splits import split_by_user, split_by_session
    from src.pairs import generate_verification_pairs, VerificationPair
    from src.metrics import compute_far, compute_frr, compute_eer, compute_accuracy, evaluate_verification
    from src.baseline import BaselineVerifier
except ImportError:
    from manifest import ResearchMetadata, ResearchManifest
    from dataset_splits import split_by_user, split_by_session
    from pairs import generate_verification_pairs, VerificationPair
    from metrics import compute_far, compute_frr, compute_eer, compute_accuracy, evaluate_verification
    from baseline import BaselineVerifier


@pytest.fixture
def sample_raw_signatures():
    """
    Constructs a controlled synthetic mini-dataset containing genuine, random, and skilled forgeries
    across 3 distinct users and 2 collection sessions.
    """
    def make_stroke(start_t=0):
        return {
            "strokeId": 0,
            "startTime": start_t,
            "endTime": start_t + 100,
            "points": [
                {"x": 10.0, "y": 20.0, "timestamp": start_t, "strokeId": 0},
                {"x": 15.0, "y": 25.0, "timestamp": start_t + 50, "strokeId": 0},
                {"x": 20.0, "y": 30.0, "timestamp": start_t + 100, "strokeId": 0},
            ]
        }

    return [
        # User 001 - Genuine samples
        {
            "signatureId": "sig_u1_g1",
            "userId": "user_001",
            "claimedUserId": "user_001",
            "signerUserId": "user_001",
            "label": "genuine",
            "forgeryType": "none",
            "collectionSession": "session_1",
            "deviceType": "mouse",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
        {
            "signatureId": "sig_u1_g2",
            "userId": "user_001",
            "claimedUserId": "user_001",
            "signerUserId": "user_001",
            "label": "genuine",
            "forgeryType": "none",
            "collectionSession": "session_2",
            "deviceType": "mouse",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
        # User 001 - Skilled Forgery by User 002
        {
            "signatureId": "sig_u1_f_skilled",
            "userId": "user_001",
            "claimedUserId": "user_001",
            "signerUserId": "user_002",
            "label": "forged",
            "forgeryType": "skilled",
            "collectionSession": "session_1",
            "deviceType": "mouse",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
        # User 002 - Genuine samples
        {
            "signatureId": "sig_u2_g1",
            "userId": "user_002",
            "claimedUserId": "user_002",
            "signerUserId": "user_002",
            "label": "genuine",
            "forgeryType": "none",
            "collectionSession": "session_1",
            "deviceType": "touch",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
        {
            "signatureId": "sig_u2_g2",
            "userId": "user_002",
            "claimedUserId": "user_002",
            "signerUserId": "user_002",
            "label": "genuine",
            "forgeryType": "none",
            "collectionSession": "session_2",
            "deviceType": "touch",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
        # User 003 - Genuine sample
        {
            "signatureId": "sig_u3_g1",
            "userId": "user_003",
            "claimedUserId": "user_003",
            "signerUserId": "user_003",
            "label": "genuine",
            "forgeryType": "none",
            "collectionSession": "session_1",
            "deviceType": "stylus",
            "totalPoints": 3,
            "durationMs": 100,
            "strokes": [make_stroke(0)]
        },
    ]


def test_research_metadata_parsing(sample_raw_signatures):
    meta = ResearchMetadata.from_raw_record(sample_raw_signatures[2])
    assert meta.signatureId == "sig_u1_f_skilled"
    assert meta.claimedUserId == "user_001"
    assert meta.signerUserId == "user_002"
    assert meta.label == "forged"
    assert meta.forgeryType == "skilled"
    assert meta.collectionSession == "session_1"


def test_manifest_audit_statistics(sample_raw_signatures):
    manifest = ResearchManifest.from_records(sample_raw_signatures)
    audit = manifest.audit()

    assert audit['total_signatures'] == 6
    assert audit['unique_signers'] == 3
    assert audit['unique_claimed_identities'] == 3
    assert audit['genuine_count'] == 5
    assert audit['forged_count'] == 1
    assert audit['skilled_forgery_count'] == 1
    assert audit['missing_labels'] == 0
    assert len(audit['duplicate_ids']) == 0


def test_duplicate_signature_detection(sample_raw_signatures):
    # Inject duplicate signature ID
    dup_records = sample_raw_signatures + [sample_raw_signatures[0]]
    manifest = ResearchManifest.from_records(dup_records)
    audit = manifest.audit()

    assert len(audit['duplicate_ids']) == 1
    assert "sig_u1_g1" in audit['duplicate_ids']


def test_user_disjoint_splitting(sample_raw_signatures):
    train, val, test = split_by_user(sample_raw_signatures, train_ratio=0.34, val_ratio=0.33, seed=42)

    train_users = set(r.get('claimedUserId') for r in train)
    val_users = set(r.get('claimedUserId') for r in val)
    test_users = set(r.get('claimedUserId') for r in test)

    # Verify zero overlap between user splits
    assert len(train_users.intersection(val_users)) == 0
    assert len(train_users.intersection(test_users)) == 0
    assert len(val_users.intersection(test_users)) == 0


def test_session_aware_splitting(sample_raw_signatures):
    s1_train, s2_val, _ = split_by_session(
        sample_raw_signatures,
        train_sessions=['session_1'],
        val_sessions=['session_2'],
        test_sessions=['session_3']
    )

    for r in s1_train:
        assert r.get('collectionSession') == 'session_1'

    for r in s2_val:
        assert r.get('collectionSession') == 'session_2'


def test_pair_generation(sample_raw_signatures):
    pairs = generate_verification_pairs(sample_raw_signatures, include_features=True, target_len=100)

    # Find skilled forgery pair
    skilled_pairs = [p for p in pairs if p.pair_type == 'skilled_forgery']
    assert len(skilled_pairs) >= 1
    sp = skilled_pairs[0]
    assert sp.claimed_user_id == "user_001"
    assert sp.signer_2_id == "user_002"
    assert sp.is_match is False

    # Find genuine pairs
    genuine_pairs = [p for p in pairs if p.pair_type == 'genuine']
    assert len(genuine_pairs) >= 2
    gp = genuine_pairs[0]
    assert gp.signer_1_id == gp.signer_2_id
    assert gp.is_match is True


def test_insufficient_data_metrics_handling():
    # Only genuine samples, no forged samples
    y_true = [1, 1, 1]
    distances = [0.1, 0.2, 0.15]

    res = evaluate_verification(y_true, distances)
    assert res['status'] == 'insufficient_data'
    assert res['far'] is None
    assert res['frr'] is None
    assert res['eer'] is None


def test_baseline_threshold_calibration_separation():
    # Synthetic validation set pairs
    verifier = BaselineVerifier(metric='euclidean')

    seq_a = np.zeros((100, 10))
    seq_b = np.zeros((100, 10)) # distance 0.0
    seq_c = np.ones((100, 10)) * 2.0 # distance 2.0

    val_pairs = [
        VerificationPair("p1", "s1", "s2", "u1", "u1", "u1", "genuine", True, seq_a, seq_b),
        VerificationPair("p2", "s1", "s3", "u1", "u1", "u2", "random_forgery", False, seq_a, seq_c),
    ]

    # Calibrate exclusively on validation pairs
    tau_star = verifier.calibrate_threshold(val_pairs)
    assert verifier.calibrated_threshold is not None
    assert tau_star >= 0.0

    # Test prediction uses calibrated threshold
    is_match, dist = verifier.predict(seq_a, seq_b)
    assert is_match is True
    assert dist == 0.0
