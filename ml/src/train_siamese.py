import os
import random
import logging
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

try:
    from config import (
        DEFAULT_SEQUENCE_LENGTH,
        EMBEDDING_DIM,
        DEFAULT_BATCH_SIZE,
        DEFAULT_LEARNING_RATE,
        DEFAULT_MARGIN,
        DEFAULT_EPOCHS,
        RANDOM_SEED,
        CHECKPOINT_DIR,
    )
    from .siamese_model import SignatureEncoder, SiameseNetwork
    from .siamese_dataset import SiamesePairDataset
    from .siamese_loss import ContrastiveLoss
    from .pairs import VerificationPair
    from .evaluate_siamese import (
        calibrate_siamese_threshold,
        evaluate_siamese_pairs,
        evaluate_records_gallery_protocol
    )
except ImportError:
    from config import (
        DEFAULT_SEQUENCE_LENGTH,
        EMBEDDING_DIM,
        DEFAULT_BATCH_SIZE,
        DEFAULT_LEARNING_RATE,
        DEFAULT_MARGIN,
        DEFAULT_EPOCHS,
        RANDOM_SEED,
        CHECKPOINT_DIR,
    )
    from siamese_model import SignatureEncoder, SiameseNetwork
    from siamese_dataset import SiamesePairDataset
    from siamese_loss import ContrastiveLoss
    from pairs import VerificationPair
    from evaluate_siamese import (
        calibrate_siamese_threshold,
        evaluate_siamese_pairs,
        evaluate_records_gallery_protocol
    )

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed: int = RANDOM_SEED):
    """
    Sets random seeds for reproducibility across Python, NumPy, and PyTorch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    model: SiameseNetwork,
    filepath: Path,
    metadata: Dict[str, Any]
):
    """
    Saves PyTorch Siamese model checkpoint along with experiment metadata.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder.state_dict(),
        "metadata": metadata,
    }
    torch.save(checkpoint, filepath)
    logger.info(f"Saved Siamese model checkpoint to {filepath}")


def load_checkpoint(
    filepath: Path,
    device: str = 'cpu'
) -> Tuple[SiameseNetwork, Dict[str, Any]]:
    """
    Loads a saved Siamese model checkpoint and returns (model, metadata).
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    try:
        checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(filepath, map_location=device)
    meta = checkpoint.get("metadata", {})

    feat_dim = meta.get("feature_dim", 10)
    seq_len = meta.get("sequence_length", DEFAULT_SEQUENCE_LENGTH)
    emb_dim = meta.get("embedding_dim", EMBEDDING_DIM)
    norm_emb = meta.get("use_l2_norm", meta.get("normalize_embeddings", True))

    encoder = SignatureEncoder(
        feature_dim=feat_dim,
        sequence_length=seq_len,
        embedding_dim=emb_dim,
        normalize_embeddings=norm_emb
    )
    model = SiameseNetwork(encoder=encoder)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "encoder_state_dict" in checkpoint:
        model.encoder.load_state_dict(checkpoint["encoder_state_dict"])

    model.to(device)
    model.eval()
    return model, meta


def train_siamese_model(
    train_pairs: List[VerificationPair],
    val_pairs: Optional[List[VerificationPair]] = None,
    val_records: Optional[List[Dict[str, Any]]] = None,
    feature_dim: int = 10,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = 0.0008,
    margin: float = DEFAULT_MARGIN,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = RANDOM_SEED,
    checkpoint_name: str = "siamese_best.pt",
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    High-Performance Training Pipeline for Online Signature Verification:
    - Trajectory data augmentation (isotropic scale, jitter)
    - Dynamic epoch subsampling to eliminate identity memorization
    - AdamW with weight decay (1e-3)
    - CosineAnnealingLR schedule
    - Metric-driven checkpoint selection minimizing validation EER
    """
    set_seed(seed)

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not train_pairs:
        logger.warning("Train pair list is empty. Aborting training.")
        return {
            "status": "insufficient_data",
            "message": "Cannot train Siamese model: Train pair dataset is empty.",
            "history": []
        }

    # Training dataset with trajectory data augmentation
    train_dataset = SiamesePairDataset(
        pairs=train_pairs,
        target_len=sequence_length,
        augment=True
    )

    if len(train_dataset) == 0:
        logger.warning("Train dataset contains 0 valid pair samples.")
        return {
            "status": "insufficient_data",
            "message": "Train dataset contains 0 valid feature pairs.",
            "history": []
        }

    effective_batch_size = min(batch_size, len(train_dataset))
    samples_per_epoch = min(len(train_dataset), 2560)

    # Validation dataset (without augmentation)
    has_val_pairs = val_pairs is not None and len(val_pairs) > 0
    if has_val_pairs:
        val_dataset = SiamesePairDataset(pairs=val_pairs, target_len=sequence_length, augment=False)
        val_loader = DataLoader(val_dataset, batch_size=min(batch_size, len(val_dataset)), shuffle=False)
    else:
        val_loader = None

    # Instantiate DWSCNN architecture
    encoder = SignatureEncoder(
        feature_dim=feature_dim,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        normalize_embeddings=True,
        dropout=0.35
    )
    model = SiameseNetwork(encoder=encoder).to(device)

    criterion = ContrastiveLoss(margin=margin, pos_weight=1.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_metric_score = float('inf')  # Lower is better (validation EER)
    best_checkpoint_path = CHECKPOINT_DIR / checkpoint_name
    best_epoch = 1
    patience_counter = 0
    history = []

    logger.info(
        f"Starting Siamese Training: Epochs={epochs}, BatchSize={effective_batch_size}, "
        f"LR={learning_rate}, Margin={margin}, EmbeddingDim={embedding_dim}, Device={device}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0

        # Dynamic balanced subsampling per epoch
        epoch_sampler = RandomSampler(train_dataset, replacement=False, num_samples=samples_per_epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=effective_batch_size,
            sampler=epoch_sampler,
            drop_last=False
        )

        batch_count = 0
        for x1, x2, label, _ in train_loader:
            x1, x2, label = x1.to(device), x2.to(device), label.to(device)

            optimizer.zero_grad()
            emb1, emb2 = model(x1, x2)
            loss = criterion(emb1, emb2, label)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * x1.size(0)
            batch_count += x1.size(0)

        train_loss = train_loss / max(batch_count, 1)

        # Validation evaluation
        val_loss = 0.0
        val_eer = None
        val_acc = None

        if val_records is not None and len(val_records) > 0:
            # Multi-template gallery evaluation on validation signers
            model.eval()
            val_eval = evaluate_records_gallery_protocol(
                model=model,
                records=val_records,
                num_enrollment=5,
                device=device
            )
            val_eer = val_eval['eer']
            val_acc = val_eval['accuracy']
            metric_current = val_eer
        elif val_loader is not None:
            model.eval()
            with torch.no_grad():
                for vx1, vx2, vlabel, _ in val_loader:
                    vx1, vx2, vlabel = vx1.to(device), vx2.to(device), vlabel.to(device)
                    vemb1, vemb2 = model(vx1, vx2)
                    vloss = criterion(vemb1, vemb2, vlabel)
                    val_loss += vloss.item() * vx1.size(0)
            val_loss = val_loss / len(val_dataset)

            _, val_meta = calibrate_siamese_threshold(model, val_pairs, device=device)
            val_eer = val_meta.get("val_eer", None)
            val_acc = (1.0 - val_eer) if val_eer is not None else None
            metric_current = val_eer if (val_eer is not None and np.isfinite(val_eer)) else val_loss
        else:
            val_loss = train_loss
            metric_current = train_loss

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_eer": round(val_eer, 6) if val_eer is not None else None,
            "val_accuracy": round(val_acc, 6) if val_acc is not None else None,
            "lr": round(current_lr, 6)
        }
        history.append(epoch_stats)

        is_best = False
        if metric_current < best_metric_score:
            best_metric_score = metric_current
            best_epoch = epoch
            is_best = True
            patience_counter = 0

            meta = {
                "architecture": "Siamese DWSCNN + Multi-Modal Kinematic Trajectory Fusion",
                "feature_dim": feature_dim,
                "sequence_length": sequence_length,
                "embedding_dim": embedding_dim,
                "learning_rate": learning_rate,
                "batch_size": effective_batch_size,
                "margin": margin,
                "random_seed": seed,
                "epoch": epoch,
                "val_loss": round(val_loss, 6),
                "val_eer": round(val_eer, 6) if val_eer is not None else None,
                "val_accuracy": round(val_acc, 6) if val_acc is not None else None,
                "history": history,
            }
            save_checkpoint(model, best_checkpoint_path, meta)
        else:
            patience_counter += 1

        star = " ★ [BEST]" if is_best else ""
        eer_str = f" | Val EER: {val_eer * 100:.2f}%" if val_eer is not None else ""
        acc_str = f" | Val Acc: {val_acc * 100:.2f}%" if val_acc is not None else ""
        print(f"Epoch [{epoch:2d}/{epochs:2d}] | Train Loss: {train_loss:.5f}{acc_str}{eer_str} | LR: {current_lr:.6f}{star}")

        if patience_counter >= 3 and epoch >= 6:
            print(f"\n[Early Stopping Triggered] Peak generalization reached at Epoch {best_epoch}. Stopping training to prevent overfitting.")
            break

    # Reload best saved checkpoint
    best_model, meta_out = load_checkpoint(best_checkpoint_path, device=device)

    return {
        "status": "success",
        "checkpoint_path": str(best_checkpoint_path),
        "best_epoch": meta_out.get("epoch", best_epoch),
        "best_val_loss": meta_out.get("val_loss", 0.0),
        "best_val_eer": meta_out.get("val_eer"),
        "best_val_accuracy": meta_out.get("val_accuracy"),
        "history": history,
        "metadata": meta_out
    }
