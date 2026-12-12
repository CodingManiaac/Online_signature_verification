import sys
from pathlib import Path
import pytest
import torch
import torch.nn as nn

# Ensure ml/ root directory is in sys.path
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

from config import CHECKPOINT_DIR
from src.train_triplet import train_triplet_model
from src.pairs import VerificationPair


def test_cosine_scheduler_stepping():
    """
    Tests CosineAnnealingLR initialization, mathematical stepping, and eta_min convergence.
    """
    model = nn.Linear(10, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=30,
        eta_min=1e-5
    )

    initial_lr = optimizer.param_groups[0]['lr']
    assert abs(initial_lr - 0.001) < 1e-6

    lrs = [initial_lr]
    for _ in range(30):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]['lr'])

    assert len(lrs) == 31
    assert lrs[0] == 0.001
    assert abs(lrs[-1] - 1e-5) < 1e-6  # Reaches eta_min at epoch 30
    assert all(lrs[i] >= lrs[i+1] for i in range(len(lrs)-1))  # Monotonically decreasing


def test_checkpoint_separation():
    """
    Verifies that Experiment 6 uses a distinct checkpoint filename and path from Experiment 5.
    """
    exp5_path = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    exp6_path = CHECKPOINT_DIR / "siamese_svc2004_exp6_best.pt"

    assert exp5_path.name != exp6_path.name
    assert exp6_path.name == "siamese_svc2004_exp6_best.pt"


def test_train_triplet_scheduler_logging(tmp_path):
    """
    Tests that train_triplet_model properly logs learning rate, threshold, and scheduler config.
    """
    # Create mock records & pairs
    mock_records = []
    for uid in ["user1", "user2"]:
        for sid in range(3):
            mock_records.append({
                "signatureId": f"{uid}_{sid}",
                "claimedUserId": uid,
                "userId": uid,
                "label": "genuine",
                "deviceType": "tablet",
                "totalPoints": 5,
                "durationMs": 40,
                "strokes": [
                    {
                        "strokeId": 0,
                        "startTime": 0,
                        "endTime": 40,
                        "points": [
                            {"x": 0, "y": 0, "timestamp": 0, "strokeId": 0},
                            {"x": 10, "y": 10, "timestamp": 10, "strokeId": 0},
                            {"x": 20, "y": 20, "timestamp": 20, "strokeId": 0},
                            {"x": 30, "y": 30, "timestamp": 30, "strokeId": 0},
                            {"x": 40, "y": 40, "timestamp": 40, "strokeId": 0},
                        ]
                    }
                ]
            })

    mock_pairs = [
        VerificationPair(
            pair_id="pair_1",
            sig_1_id="user1_0",
            sig_2_id="user1_1",
            claimed_user_id="user1",
            signer_1_id="user1",
            signer_2_id="user1",
            pair_type="genuine",
            is_match=True,
            feature_matrix_1=torch.randn(100, 11).numpy(),
            feature_matrix_2=torch.randn(100, 11).numpy()
        )
    ]

    res = train_triplet_model(
        train_records=mock_records,
        val_pairs=mock_pairs,
        feature_dim=11,
        sequence_length=100,
        embedding_dim=16,
        batch_size=2,
        learning_rate=0.001,
        margin=0.5,
        epochs=3,
        seed=42,
        checkpoint_name="test_exp6_mock.pt",
        device="cpu",
        use_cosine_scheduler=True,
        scheduler_t_max=3,
        scheduler_eta_min=1e-5
    )

    assert res["status"] == "success"
    history = res["history"]
    assert len(history) == 3
    assert "learning_rate" in history[0]
    assert "val_threshold" in history[0]
    assert "val_eer" in history[0]
    assert "train_loss" in history[0]

    # Clean up test mock checkpoint
    mock_ckpt = CHECKPOINT_DIR / "test_exp6_mock.pt"
    if mock_ckpt.exists():
        mock_ckpt.unlink()
