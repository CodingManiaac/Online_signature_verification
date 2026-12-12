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
    from src.features import process_raw_signature_to_sequence
    from src.dataset_splits import split_by_user
    from src.pairs import generate_verification_pairs
    from src.train_siamese import train_siamese_model, load_checkpoint
    from src.evaluate_siamese import evaluate_siamese_pairs, extract_embedding
except ImportError:
    from svc2004_loader import SVC2004DataLoader
    from features import process_raw_signature_to_sequence
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_siamese import train_siamese_model, load_checkpoint
    from evaluate_siamese import evaluate_siamese_pairs, extract_embedding


@pytest.fixture
def svc_loader():
    return SVC2004DataLoader()


def test_svc2004_file_discovery(svc_loader):
    files = svc_loader.find_svc2004_files()
    assert len(files) == 1600, f"Expected 1,600 SVC-2004 files, found {len(files)}"


def test_svc2004_parse_genuine_sample(svc_loader):
    files = svc_loader.find_svc2004_files()
    u1s1_file = [f for f in files if f.name.upper() == 'U1S1.TXT'][0]
    rec = svc_loader.parse_txt_file(u1s1_file)

    assert rec is not None
    assert rec['signatureId'] == 'svc2004_U001_S001'
    assert rec['claimedUserId'] == 'user_001'
    assert rec['signerUserId'] == 'user_001'
    assert rec['label'] == 'genuine'
    assert rec['forgeryType'] == 'none'
    assert rec['collectionSession'] == 'session_1'
    assert rec['deviceType'] == 'stylus'
    assert rec['totalPoints'] > 0
    assert len(rec['strokes']) > 0


def test_svc2004_parse_forged_sample(svc_loader):
    files = svc_loader.find_svc2004_files()
    u1s21_file = [f for f in files if f.name.upper() == 'U1S21.TXT'][0]
    rec = svc_loader.parse_txt_file(u1s21_file)

    assert rec is not None
    assert rec['signatureId'] == 'svc2004_U001_S021'
    assert rec['claimedUserId'] == 'user_001'
    assert rec['signerUserId'] != rec['claimedUserId']
    assert rec['label'] == 'forged'
    assert rec['forgeryType'] == 'skilled'
    assert rec['collectionSession'] == 'session_1'


def test_svc2004_preprocessing_sequence_shape(svc_loader):
    files = svc_loader.find_svc2004_files()
    rec = svc_loader.parse_txt_file(files[0])

    seq, names, meta = process_raw_signature_to_sequence(rec, target_len=100)

    assert seq.shape == (100, 10)
    assert not np.isnan(seq).any()
    assert not np.isinf(seq).any()
    assert len(names) == 10
    assert meta['hasHardwarePressure'] is False


def test_svc2004_full_dataset_user_splits(svc_loader):
    records = svc_loader.load_dataset()
    assert len(records) == 1600

    train, val, test = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=42)

    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0

    train_signers = set(r['claimedUserId'] for r in train)
    val_signers = set(r['claimedUserId'] for r in val)
    test_signers = set(r['claimedUserId'] for r in test)

    # 40 users total -> 24 train (60%), 8 val (20%), 8 test (20%)
    assert len(train_signers) == 24
    assert len(val_signers) == 8
    assert len(test_signers) == 8

    # Strict zero-overlap user identity leakage assertion
    assert len(train_signers.intersection(val_signers)) == 0
    assert len(train_signers.intersection(test_signers)) == 0
    assert len(val_signers.intersection(test_signers)) == 0


def test_svc2004_pair_generation(svc_loader):
    # Load user 1 records (20 genuine, 20 skilled forgeries)
    files = svc_loader.find_svc2004_files()[:40]
    u1_records = [svc_loader.parse_txt_file(f) for f in files]

    pairs = generate_verification_pairs(u1_records, include_features=True, target_len=100)

    genuine_pairs = [p for p in pairs if p.pair_type == 'genuine']
    skilled_pairs = [p for p in pairs if p.pair_type == 'skilled_forgery']

    # For 20 genuine samples: 20 * 19 / 2 = 190 genuine pairs
    assert len(genuine_pairs) == 190
    for gp in genuine_pairs:
        assert gp.is_match is True

    # For 20 genuine & 20 skilled forgeries: 20 * 20 = 400 skilled forgery pairs
    assert len(skilled_pairs) == 400
    for sp in skilled_pairs:
        assert sp.is_match is False


def test_svc2004_button_state_pen_touchdown_verification(svc_loader):
    files = svc_loader.find_svc2004_files()
    u1s1_file = [f for f in files if f.name.upper() == 'U1S1.TXT'][0]
    rec = svc_loader.parse_txt_file(u1s1_file)

    # Verify strokes were correctly split at ButtonState == 0
    strokes = rec['strokes']
    assert len(strokes) > 1
    for s_idx, s in enumerate(strokes):
        assert s['strokeId'] == s_idx
        # First point in each stroke has strokeId equal to stroke index
        assert s['points'][0]['strokeId'] == s_idx


def test_svc2004_regression_skilled_forgery_never_positive_pair(svc_loader):
    files = svc_loader.find_svc2004_files()[:40]
    records = [svc_loader.parse_txt_file(f) for f in files]

    pairs = generate_verification_pairs(records, include_features=False)

    for p in pairs:
        # If any signature in the pair is a skilled forgery, is_match MUST be False
        if p.signer_1_id != p.claimed_user_id or p.signer_2_id != p.claimed_user_id:
            assert p.is_match is False
            assert p.pair_type in ('skilled_forgery', 'random_forgery')


def test_svc2004_regression_random_impostor_pairs_are_negative(svc_loader):
    # Load genuine signatures of U1 and U2
    files = svc_loader.find_svc2004_files()
    u1_g = [svc_loader.parse_txt_file(f) for f in files if 'U1S1.TXT' in f.name.upper() or 'U1S2.TXT' in f.name.upper()]
    u2_g = [svc_loader.parse_txt_file(f) for f in files if 'U2S1.TXT' in f.name.upper() or 'U2S2.TXT' in f.name.upper()]

    records = u1_g + u2_g
    pairs = generate_verification_pairs(records, include_features=False)

    random_pairs = [p for p in pairs if p.pair_type == 'random_forgery']
    assert len(random_pairs) > 0

    for rp in random_pairs:
        assert rp.is_match is False
        assert rp.signer_1_id != rp.signer_2_id


def test_svc2004_siamese_training_and_checkpoint_reload(svc_loader):
    # Load 3 users of SVC-2004 (120 records) for fast integration test
    files = svc_loader.find_svc2004_files()[:120]
    records = [svc_loader.parse_txt_file(f) for f in files]

    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=42)

    train_pairs = generate_verification_pairs(train_recs, include_features=True, target_len=100, max_random_pairs_per_user=5)
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=5)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=5)

    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_name = "test_svc2004_siamese.pt"
        result = train_siamese_model(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            feature_dim=10,
            sequence_length=100,
            embedding_dim=64,
            batch_size=16,
            learning_rate=0.001,
            epochs=2,
            seed=42,
            checkpoint_name=ckpt_name
        )

        assert result['status'] == 'success'
        ckpt_path = Path(result['checkpoint_path'])
        assert ckpt_path.exists()

        reloaded_model, meta = load_checkpoint(ckpt_path)
        seq, _, _ = process_raw_signature_to_sequence(records[0], target_len=100)
        emb = extract_embedding(reloaded_model, seq)

        assert emb.shape == (64,)
        assert not np.isnan(emb).any()

        eval_res = evaluate_siamese_pairs(
            model=reloaded_model,
            pairs=test_pairs,
            threshold=result['calibrated_val_threshold'],
            metric='euclidean'
        )
        assert eval_res['status'] == 'success'
        assert eval_res['far'] is not None
        assert eval_res['frr'] is not None
        assert eval_res['eer'] is not None
        assert eval_res['accuracy'] is not None


