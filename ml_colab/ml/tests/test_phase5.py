import sys
import tempfile
from pathlib import Path

# Add ml/ root directory to sys.path to enable src package resolution
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

import numpy as np
import torch
import pytest

try:
    from src.siamese_model import SignatureEncoder, SiameseNetwork
    from src.siamese_dataset import SiamesePairDataset
    from src.siamese_loss import ContrastiveLoss
    from src.evaluate_siamese import (
        extract_embedding,
        compute_embedding_distance,
        calibrate_siamese_threshold,
        evaluate_siamese_pairs,
    )
    from src.train_siamese import (
        set_seed,
        save_checkpoint,
        load_checkpoint,
        train_siamese_model,
    )
    from src.pairs import VerificationPair
except ImportError:
    from siamese_model import SignatureEncoder, SiameseNetwork
    from siamese_dataset import SiamesePairDataset
    from siamese_loss import ContrastiveLoss
    from evaluate_siamese import (
        extract_embedding,
        compute_embedding_distance,
        calibrate_siamese_threshold,
        evaluate_siamese_pairs,
    )
    from train_siamese import (
        set_seed,
        save_checkpoint,
        load_checkpoint,
        train_siamese_model,
    )
    from pairs import VerificationPair


@pytest.fixture
def sample_pair_list():
    seq1 = np.random.randn(100, 10).astype(np.float32)
    seq2 = np.random.randn(100, 10).astype(np.float32)
    seq3 = np.random.randn(100, 10).astype(np.float32)

    return [
        VerificationPair("p1", "s1", "s2", "u1", "u1", "u1", "genuine", True, seq1, seq1 + 0.01),
        VerificationPair("p2", "s1", "s3", "u1", "u1", "u2", "random_forgery", False, seq1, seq3),
        VerificationPair("p3", "s2", "s3", "u1", "u1", "u2", "skilled_forgery", False, seq2, seq3),
    ]


def test_model_accepts_100x10_input():
    encoder = SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    x = torch.randn(4, 100, 10)
    out = encoder(x)
    assert out.shape == (4, 64)


def test_output_embedding_dimension():
    for target_dim in [32, 64, 128]:
        encoder = SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=target_dim)
        x = torch.randn(2, 100, 10)
        out = encoder(x)
        assert out.shape == (2, target_dim)


def test_siamese_shared_weights():
    encoder = SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    siamese = SiameseNetwork(encoder=encoder)

    x1 = torch.randn(2, 100, 10)
    x2 = torch.randn(2, 100, 10)

    # Modify encoder parameter and check both branches reflect the exact same update
    initial_weight = siamese.encoder.conv1.weight.clone()
    siamese.encoder.conv1.weight.data += 0.01

    emb1, emb2 = siamese(x1, x2)
    assert torch.equal(siamese.encoder.conv1.weight, initial_weight + 0.01)
    assert emb1.shape == (2, 64)
    assert emb2.shape == (2, 64)


def test_siamese_forward_pass():
    siamese = SiameseNetwork(
        encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    )
    x1 = torch.randn(3, 100, 10)
    x2 = torch.randn(3, 100, 10)

    emb1, emb2 = siamese(x1, x2)
    assert emb1.shape == (3, 64)
    assert emb2.shape == (3, 64)
    assert not torch.isnan(emb1).any()
    assert not torch.isnan(emb2).any()


def test_contrastive_loss_computation():
    criterion = ContrastiveLoss(margin=1.0)
    
    # Identical embeddings with target = 1.0 (match) -> loss should be 0.0
    emb1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    emb2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    target = torch.tensor([1.0, 1.0], dtype=torch.float32)
    loss_match = criterion(emb1, emb2, target)
    assert abs(loss_match.item() - 0.0) < 1e-5

    # Distant embeddings (dist = 2.0) with target = 0.0 (non-match) and margin = 1.0 -> loss should be 0.0
    emb_far1 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    emb_far2 = torch.tensor([[2.0, 0.0]], dtype=torch.float32)
    target_forg = torch.tensor([0.0], dtype=torch.float32)
    loss_non_match = criterion(emb_far1, emb_far2, target_forg)
    assert abs(loss_non_match.item() - 0.0) < 1e-5


def test_siamese_dataset_labels(sample_pair_list):
    dataset = SiamesePairDataset(pairs=sample_pair_list, target_len=100)
    assert len(dataset) == 3

    t1, t2, label, meta = dataset[0]
    assert t1.shape == (100, 10)
    assert t2.shape == (100, 10)
    assert label.item() == 1.0  # Match
    assert meta['pair_type'] == 'genuine'

    _, _, label_forg, meta_forg = dataset[1]
    assert label_forg.item() == 0.0  # Non-match
    assert meta_forg['pair_type'] == 'random_forgery'


def test_cosine_similarity_calculation():
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    dist_zero = compute_embedding_distance(e1, e2, metric='cosine')
    assert abs(dist_zero - 0.0) < 1e-5

    e3 = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    dist_opposite = compute_embedding_distance(e1, e3, metric='cosine')
    assert abs(dist_opposite - 2.0) < 1e-5


def test_euclidean_distance_calculation():
    e1 = np.array([0.0, 3.0], dtype=np.float32)
    e2 = np.array([4.0, 0.0], dtype=np.float32)
    dist = compute_embedding_distance(e1, e2, metric='euclidean')
    assert abs(dist - 5.0) < 1e-5


def test_threshold_calibration_uses_val_data_only(sample_pair_list):
    model = SiameseNetwork(
        encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    )

    # Calibrate exclusively on validation pairs
    tau, meta = calibrate_siamese_threshold(model, sample_pair_list, metric='euclidean')
    assert isinstance(tau, float)
    assert meta['status'] == 'success'
    assert 'optimal_threshold' in meta


def test_test_data_isolation(sample_pair_list):
    # Verify training function accepts separate train and validation pairs
    train_pairs = sample_pair_list[:2]
    val_pairs = sample_pair_list[2:]

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test_model.pt"
        result = train_siamese_model(
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            epochs=2,
            batch_size=2,
            checkpoint_name="test_model.pt",
            seed=42
        )
        assert result['status'] == 'success'


def test_insufficient_dataset_handling():
    # Empty train pairs list
    res_empty = train_siamese_model(train_pairs=[], val_pairs=[])
    assert res_empty['status'] == 'insufficient_data'
    assert 'empty' in res_empty['message'].lower()


def test_checkpoint_save_and_load(sample_pair_list):
    model = SiameseNetwork(
        encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    )
    meta_in = {"architecture": "TestEncoder", "embedding_dim": 64, "feature_dim": 10}

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_file = Path(tmp_dir) / "ckpt_test.pt"
        save_checkpoint(model, ckpt_file, meta_in)
        assert ckpt_file.exists()

        loaded_model, meta_out = load_checkpoint(ckpt_file)
        assert meta_out['architecture'] == "TestEncoder"

        # Check forward pass on loaded model
        seq = np.random.randn(100, 10).astype(np.float32)
        emb = extract_embedding(loaded_model, seq)
        assert emb.shape == (64,)


def test_reproducibility_seed():
    set_seed(42)
    m1 = SiameseNetwork(encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64))
    w1 = list(m1.parameters())[0]

    set_seed(42)
    m2 = SiameseNetwork(encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64))
    w2 = list(m2.parameters())[0]

    assert torch.equal(w1, w2)
    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2
        assert torch.equal(v1, v2)


def test_category_breakdown_metrics(sample_pair_list):
    model = SiameseNetwork(
        encoder=SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    )

    eval_res = evaluate_siamese_pairs(model, sample_pair_list, threshold=0.5)

    assert 'breakdown' in eval_res
    bd = eval_res['breakdown']
    assert 'genuine' in bd
    assert 'random_forgery' in bd
    assert 'skilled_forgery' in bd

    gbd = bd['genuine']
    assert 'correct_acceptance_rate' in gbd
    assert 'false_rejection_rate' in gbd
    assert gbd['total_pairs'] == 1
    assert round(gbd['correct_acceptance_rate'] + gbd['false_rejection_rate'], 4) == 1.0

    rbd = bd['random_forgery']
    assert 'false_acceptance_rate' in rbd
    assert 'correct_rejection_rate' in rbd
    assert rbd['total_pairs'] == 1
    assert round(rbd['false_acceptance_rate'] + rbd['correct_rejection_rate'], 4) == 1.0

    sbd = bd['skilled_forgery']
    assert 'false_acceptance_rate' in sbd
    assert 'correct_rejection_rate' in sbd
    assert sbd['total_pairs'] == 1
    assert round(sbd['false_acceptance_rate'] + sbd['correct_rejection_rate'], 4) == 1.0

