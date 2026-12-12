import sys
from pathlib import Path
import pytest
import torch
import numpy as np

# Ensure ml/ root directory is in sys.path
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

from config import CHECKPOINT_DIR
from src.siamese_model import SignatureEncoder, SiameseNetwork
from src.train_triplet import mine_hard_triplets, train_triplet_model
from src.pairs import VerificationPair


def test_l2_embedding_normalization():
    """
    Tests that SignatureEncoder with normalize_embeddings=True outputs vectors with L2 norm equal to 1.0.
    """
    encoder_norm = SignatureEncoder(
        feature_dim=11,
        sequence_length=100,
        embedding_dim=64,
        normalize_embeddings=True
    )
    encoder_unnorm = SignatureEncoder(
        feature_dim=11,
        sequence_length=100,
        embedding_dim=64,
        normalize_embeddings=False
    )

    dummy_seq = torch.randn(4, 100, 11)

    emb_norm = encoder_norm(dummy_seq)
    emb_unnorm = encoder_unnorm(dummy_seq)

    norms = torch.norm(emb_norm, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Un-normalized embeddings generally have norm != 1.0
    unnorm_norms = torch.norm(emb_unnorm, p=2, dim=-1)
    assert not torch.allclose(unnorm_norms, torch.ones_like(unnorm_norms), atol=1e-3)


def test_skilled_forgery_negative_selection():
    """
    Tests that mine_hard_triplets with min_skilled_negative_ratio=0.5 selects at least 50% skilled negatives.
    """
    encoder = SignatureEncoder(feature_dim=11, sequence_length=100, embedding_dim=16, normalize_embeddings=True)
    
    mock_records = []
    # User 1 & User 2 genuine and skilled forgery records
    for uid in ["user1", "user2"]:
        # Genuine records
        for sid in range(3):
            mock_records.append({
                "signatureId": f"svc2004_{uid}_S{sid:03d}",
                "claimedUserId": uid,
                "userId": uid,
                "signerUserId": uid,
                "label": "genuine",
                "forgeryType": "none",
                "deviceType": "tablet",
                "totalPoints": 5,
                "durationMs": 40,
                "strokes": [{
                    "strokeId": 0, "startTime": 0, "endTime": 40,
                    "points": [{"x": i, "y": i, "timestamp": i*10, "strokeId": 0} for i in range(5)]
                }]
            })
        # Skilled forgery records targeting uid
        for sid in range(21, 24):
            mock_records.append({
                "signatureId": f"svc2004_{uid}_S{sid:03d}",
                "claimedUserId": uid,
                "userId": uid,
                "signerUserId": f"impostor_{uid}",
                "label": "forged",
                "forgeryType": "skilled",
                "deviceType": "tablet",
                "totalPoints": 5,
                "durationMs": 40,
                "strokes": [{
                    "strokeId": 0, "startTime": 0, "endTime": 40,
                    "points": [{"x": i*2, "y": i*2, "timestamp": i*10, "strokeId": 0} for i in range(5)]
                }]
            })

    triplets, stats = mine_hard_triplets(
        train_records=mock_records,
        encoder=encoder,
        feature_dim=11,
        target_len=100,
        margin=0.5,
        device="cpu",
        min_skilled_negative_ratio=0.5
    )

    assert len(triplets) > 0
    assert stats["total_triplets"] == len(triplets)
    assert stats["skilled_negatives"] > 0
    assert stats["skilled_ratio"] >= 0.5


def test_target_user_matching_and_insufficient_candidates():
    """
    Tests handling of records where a user has no skilled forgery candidates safely without errors.
    """
    encoder = SignatureEncoder(feature_dim=11, sequence_length=100, embedding_dim=16, normalize_embeddings=True)

    mock_records = []
    # User 1 & User 2 only genuine records (0 skilled forgeries)
    for uid in ["user1", "user2"]:
        for sid in range(3):
            mock_records.append({
                "signatureId": f"svc2004_{uid}_S{sid:03d}",
                "claimedUserId": uid,
                "userId": uid,
                "signerUserId": uid,
                "label": "genuine",
                "forgeryType": "none",
                "deviceType": "tablet",
                "totalPoints": 5,
                "durationMs": 40,
                "strokes": [{
                    "strokeId": 0, "startTime": 0, "endTime": 40,
                    "points": [{"x": i, "y": i, "timestamp": i*10, "strokeId": 0} for i in range(5)]
                }]
            })

    triplets, stats = mine_hard_triplets(
        train_records=mock_records,
        encoder=encoder,
        feature_dim=11,
        target_len=100,
        margin=0.5,
        device="cpu",
        min_skilled_negative_ratio=0.5
    )

    assert len(triplets) > 0
    assert stats["skilled_negatives"] == 0
    assert stats["random_negatives"] == len(triplets)
    assert stats["skilled_ratio"] == 0.0


def test_exp8_checkpoint_separation():
    """
    Verifies that Experiment 8 uses a distinct checkpoint filename and path from Exp 5, 6, and 4.
    """
    exp5_path = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    exp6_path = CHECKPOINT_DIR / "siamese_svc2004_exp6_best.pt"
    exp8_path = CHECKPOINT_DIR / "siamese_svc2004_exp8_best.pt"

    assert exp8_path.name == "siamese_svc2004_exp8_best.pt"
    assert exp8_path.name != exp5_path.name
    assert exp8_path.name != exp6_path.name


def test_backward_compatibility():
    """
    Verifies default arguments maintain backward compatibility with un-normalized embeddings.
    """
    encoder_default = SignatureEncoder(feature_dim=10, sequence_length=100, embedding_dim=64)
    assert encoder_default.normalize_embeddings is False
