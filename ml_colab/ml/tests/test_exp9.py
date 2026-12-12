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
from src.train_siamese import save_checkpoint, load_checkpoint
from src.evaluate_siamese import calibrate_siamese_threshold
from src.pairs import VerificationPair


def test_exp9_normalization_disabled():
    """
    Verifies that Experiment 9 with normalize_embeddings=False outputs unnormalized vectors.
    """
    encoder_unnorm = SignatureEncoder(
        feature_dim=11,
        sequence_length=100,
        embedding_dim=64,
        normalize_embeddings=False
    )

    dummy_seq = torch.randn(4, 100, 11)
    emb_unnorm = encoder_unnorm(dummy_seq)
    norms = torch.norm(emb_unnorm, p=2, dim=-1)

    assert encoder_unnorm.normalize_embeddings is False
    assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-3)


def test_exp9_skilled_mining_enabled():
    """
    Verifies that skilled-forgery mining remains enabled in Experiment 9 (min_skilled_negative_ratio=0.5).
    """
    encoder = SignatureEncoder(feature_dim=11, sequence_length=100, embedding_dim=16, normalize_embeddings=False)

    mock_records = []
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
    assert stats["skilled_negatives"] > 0
    assert stats["skilled_ratio"] >= 0.5


def test_exp9_checkpoint_separation():
    """
    Verifies distinct checkpoint path for Experiment 9 (siamese_svc2004_exp9_best.pt).
    """
    exp5_path = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    exp8_path = CHECKPOINT_DIR / "siamese_svc2004_exp8_best.pt"
    exp9_path = CHECKPOINT_DIR / "siamese_svc2004_exp9_best.pt"

    assert exp9_path.name == "siamese_svc2004_exp9_best.pt"
    assert exp9_path.name != exp5_path.name
    assert exp9_path.name != exp8_path.name


def test_exp9_backward_compatible_checkpoint_loading(tmp_path):
    """
    Verifies that load_checkpoint accurately reconstructs an Experiment 9 unnormalized model.
    """
    model = SiameseNetwork(encoder=SignatureEncoder(feature_dim=11, sequence_length=100, embedding_dim=64, normalize_embeddings=False))
    meta_in = {"use_l2_norm": False, "min_skilled_negative_ratio": 0.5, "feature_dim": 11}

    mock_ckpt_file = tmp_path / "exp9_mock.pt"
    save_checkpoint(model, mock_ckpt_file, meta_in)

    reloaded_model, meta_out = load_checkpoint(mock_ckpt_file)
    assert meta_out["use_l2_norm"] is False
    assert reloaded_model.encoder.normalize_embeddings is False


def test_exp9_validation_only_threshold_calibration():
    """
    Verifies that calibrate_siamese_threshold calculates threshold strictly on validation pairs.
    """
    model = SiameseNetwork(encoder=SignatureEncoder(feature_dim=11, sequence_length=100, embedding_dim=16, normalize_embeddings=False))
    val_pairs = [
        VerificationPair(
            pair_id="val_1", sig_1_id="u1_s1", sig_2_id="u1_s2",
            claimed_user_id="u1", signer_1_id="u1", signer_2_id="u1",
            pair_type="genuine", is_match=True,
            feature_matrix_1=torch.randn(100, 11).numpy(),
            feature_matrix_2=torch.randn(100, 11).numpy()
        ),
        VerificationPair(
            pair_id="val_2", sig_1_id="u1_s1", sig_2_id="u1_s21",
            claimed_user_id="u1", signer_1_id="u1", signer_2_id="imp_u1",
            pair_type="skilled_forgery", is_match=False,
            feature_matrix_1=torch.randn(100, 11).numpy(),
            feature_matrix_2=torch.randn(100, 11).numpy()
        )
    ]

    tau, val_meta = calibrate_siamese_threshold(model, val_pairs, device="cpu")
    assert isinstance(tau, float)
    assert val_meta["status"] == "success"
    assert "val_eer" in val_meta
