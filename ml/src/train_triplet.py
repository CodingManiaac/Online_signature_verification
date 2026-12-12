import os
import random
import logging
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

try:
    from config import (
        DEFAULT_SEQUENCE_LENGTH,
        EMBEDDING_DIM,
        DEFAULT_BATCH_SIZE,
        DEFAULT_LEARNING_RATE,
        RANDOM_SEED,
        CHECKPOINT_DIR,
    )
    from .siamese_model import SignatureEncoder, SiameseNetwork
    from .siamese_loss import TripletLoss
    from .pairs import VerificationPair
    from .features import process_raw_signature_to_sequence
    from .evaluate_siamese import calibrate_siamese_threshold, extract_embedding
    from .train_siamese import set_seed, save_checkpoint, load_checkpoint
except ImportError:
    from config import (
        DEFAULT_SEQUENCE_LENGTH,
        EMBEDDING_DIM,
        DEFAULT_BATCH_SIZE,
        DEFAULT_LEARNING_RATE,
        RANDOM_SEED,
        CHECKPOINT_DIR,
    )
    from siamese_model import SignatureEncoder, SiameseNetwork
    from siamese_loss import TripletLoss
    from pairs import VerificationPair
    from features import process_raw_signature_to_sequence
    from evaluate_siamese import calibrate_siamese_threshold, extract_embedding
    from train_siamese import set_seed, save_checkpoint, load_checkpoint

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class TripletSignatureDataset(Dataset):
    """
    PyTorch Dataset for Triplet Signature Sequences (Anchor, Positive, Negative).
    """

    def __init__(self, triplets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], target_len: int = DEFAULT_SEQUENCE_LENGTH):
        self.triplets = triplets
        self.target_len = target_len

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq_a, seq_p, seq_n = self.triplets[idx]
        t_a = torch.tensor(seq_a, dtype=torch.float32)
        t_p = torch.tensor(seq_p, dtype=torch.float32)
        t_n = torch.tensor(seq_n, dtype=torch.float32)
        return t_a, t_p, t_n


def mine_hard_triplets(
    train_records: List[Dict[str, Any]],
    encoder: SignatureEncoder,
    feature_dim: int = 10,
    target_len: int = DEFAULT_SEQUENCE_LENGTH,
    margin: float = 0.5,
    device: str = "cpu",
    min_skilled_negative_ratio: float = 0.0
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    """
    Online Hard-Negative Mining on TRAIN SET records ONLY.
    Supports skilled-forgery aware negative sampling ratio.
    """
    encoder.eval()
    include_jerk = (feature_dim == 11)

    # Pre-extract sequences and current embeddings for all train records
    records_data = []
    for r in train_records:
        try:
            seq, _, _ = process_raw_signature_to_sequence(r, target_len=target_len, include_jerk=include_jerk)
            emb = extract_embedding(encoder, seq, device=device)
            records_data.append({
                "record": r,
                "seq": seq,
                "emb": emb,
                "claimed_user": r.get('claimedUserId') or r.get('userId'),
                "label": r.get('label', 'genuine').lower(),
                "forgery_type": r.get('forgeryType', 'none').lower()
            })
        except Exception as e:
            logger.error(f"Error processing record '{r.get('signatureId', 'unknown')}': {e}")
            continue

    if not records_data:
        return [], {"total_triplets": 0, "skilled_negatives": 0, "random_negatives": 0, "skilled_ratio": 0.0}

    # Group genuine and non-matching records per claimed user
    user_gen_map: Dict[str, List[Dict[str, Any]]] = {}
    user_nonmatch_map: Dict[str, List[Dict[str, Any]]] = {}

    for item in records_data:
        uid = item['claimed_user']
        if item['label'] == 'genuine':
            if uid not in user_gen_map:
                user_gen_map[uid] = []
            user_gen_map[uid].append(item)
        else:
            if uid not in user_nonmatch_map:
                user_nonmatch_map[uid] = []
            user_nonmatch_map[uid].append(item)

    all_items = records_data
    triplets = []
    skilled_neg_count = 0
    random_neg_count = 0

    # Mine triplets per user
    for uid, gen_items in user_gen_map.items():
        if len(gen_items) < 2:
            continue

        sk_forgeries = user_nonmatch_map.get(uid, [])
        other_gen = [it for it in all_items if it['claimed_user'] != uid and it['label'] == 'genuine']
        all_candidates = sk_forgeries + other_gen

        if not all_candidates:
            continue

        pair_idx = 0
        for i in range(len(gen_items)):
            for j in range(i + 1, len(gen_items)):
                item_a = gen_items[i]
                item_p = gen_items[j]

                emb_a = item_a['emb']
                emb_p = item_p['emb']

                use_skilled_pool = False
                if min_skilled_negative_ratio > 0.0 and len(sk_forgeries) > 0:
                    step = int(round(1.0 / min_skilled_negative_ratio)) if min_skilled_negative_ratio > 0 else 1
                    if (pair_idx % max(1, step)) == 0:
                        use_skilled_pool = True

                candidate_pool = sk_forgeries if (use_skilled_pool and len(sk_forgeries) > 0) else all_candidates
                if not candidate_pool:
                    candidate_pool = all_candidates

                min_dist = float('inf')
                best_neg = None

                for neg_item in candidate_pool:
                    d_an = float(np.linalg.norm(emb_a - neg_item['emb']))
                    if d_an < min_dist:
                        min_dist = d_an
                        best_neg = neg_item

                if best_neg is None:
                    best_neg = random.choice(candidate_pool)

                triplets.append((item_a['seq'], item_p['seq'], best_neg['seq']))

                if best_neg['claimed_user'] == uid and best_neg['label'] != 'genuine':
                    skilled_neg_count += 1
                else:
                    random_neg_count += 1

                pair_idx += 1

    total_tr = len(triplets)
    sk_ratio = float(skilled_neg_count / total_tr) if total_tr > 0 else 0.0

    stats = {
        "total_triplets": total_tr,
        "skilled_negatives": skilled_neg_count,
        "random_negatives": random_neg_count,
        "skilled_ratio": sk_ratio
    }

    return triplets, stats


def train_triplet_model(
    train_records: List[Dict[str, Any]],
    val_pairs: List[VerificationPair],
    feature_dim: int = 10,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    embedding_dim: int = EMBEDDING_DIM,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    margin: float = 0.5,
    epochs: int = 30,
    seed: int = RANDOM_SEED,
    checkpoint_name: str = "siamese_svc2004_exp4_best.pt",
    device: str = "cpu",
    use_cosine_scheduler: bool = False,
    scheduler_t_max: Optional[int] = None,
    scheduler_eta_min: float = 1e-5,
    use_l2_norm: bool = False,
    min_skilled_negative_ratio: float = 0.0
) -> Dict[str, Any]:
    """
    Dedicated Triplet Model Runner with CosineAnnealingLR, L2 Normalization, and Skilled-Forgery-Aware Mining.
    """
    set_seed(seed)

    encoder = SignatureEncoder(
        feature_dim=feature_dim,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        normalize_embeddings=use_l2_norm
    )
    model = SiameseNetwork(encoder=encoder).to(device)

    criterion = TripletLoss(margin=margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    scheduler = None
    if use_cosine_scheduler:
        t_max = scheduler_t_max if scheduler_t_max is not None else epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=scheduler_eta_min
        )

    best_val_loss = float('inf')
    best_checkpoint_path = CHECKPOINT_DIR / checkpoint_name
    history = []

    logger.info(
        f"Starting Triplet Training ({checkpoint_name}): Epochs={epochs}, BatchSize={batch_size}, "
        f"LR={learning_rate}, Margin={margin}, EmbeddingDim={embedding_dim}, Device={device}, "
        f"UseScheduler={use_cosine_scheduler}, UseL2Norm={use_l2_norm}, MinSkilledRatio={min_skilled_negative_ratio}"
    )

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']

        # 1. Hard-Negative Mining strictly on TRAIN SET records
        triplets, mining_stats = mine_hard_triplets(
            train_records=train_records,
            encoder=model.encoder,
            feature_dim=feature_dim,
            target_len=sequence_length,
            margin=margin,
            device=device,
            min_skilled_negative_ratio=min_skilled_negative_ratio
        )

        if not triplets:
            logger.warning(f"Epoch {epoch}: No valid triplets mined.")
            continue

        sk_cnt = mining_stats.get("skilled_negatives", 0)
        rnd_cnt = mining_stats.get("random_negatives", 0)
        sk_ratio = mining_stats.get("skilled_ratio", 0.0)

        logger.info(
            f"Epoch {epoch}/{epochs}: Mined {len(triplets)} triplets "
            f"({sk_cnt} Skilled [{sk_ratio*100:.1f}%], {rnd_cnt} Random [{(1-sk_ratio)*100:.1f}%])"
        )

        dataset = TripletSignatureDataset(triplets, target_len=sequence_length)
        effective_batch_size = min(batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=effective_batch_size, shuffle=True)

        # 2. Optimization Loop
        model.train()
        train_loss = 0.0

        for xa, xp, xn in loader:
            xa, xp, xn = xa.to(device), xp.to(device), xn.to(device)

            optimizer.zero_grad()
            emba = model.encoder(xa)
            embp = model.encoder(xp)
            embn = model.encoder(xn)

            loss = criterion(emba, embp, embn)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xa.size(0)

        train_loss = train_loss / len(dataset)

        # 3. Validation Evaluation & Threshold Calibration on VAL PAIRS strictly
        val_tau, val_meta = calibrate_siamese_threshold(model, val_pairs, metric='euclidean', device=device)
        val_eer = val_meta.get("val_eer", 1.0)
        val_loss = val_eer  # Proxy validation loss based on validation EER

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_eer": round(val_eer, 6),
            "val_threshold": round(val_tau, 4),
            "learning_rate": float(round(current_lr, 8)),
            "triplets_count": len(triplets),
            "skilled_negatives_count": sk_cnt,
            "random_negatives_count": rnd_cnt,
            "skilled_negative_ratio": round(sk_ratio, 4),
        }
        history.append(epoch_stats)

        # Save Best Validation Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            meta = {
                "architecture": "Siamese 1D CNN Triplet Metric Encoder",
                "feature_dim": feature_dim,
                "sequence_length": sequence_length,
                "embedding_dim": embedding_dim,
                "learning_rate": learning_rate,
                "use_cosine_scheduler": use_cosine_scheduler,
                "scheduler_t_max": scheduler_t_max if scheduler_t_max is not None else epochs,
                "scheduler_eta_min": scheduler_eta_min,
                "use_l2_norm": use_l2_norm,
                "min_skilled_negative_ratio": min_skilled_negative_ratio,
                "batch_size": effective_batch_size,
                "margin": margin,
                "random_seed": seed,
                "epoch": epoch,
                "val_loss": round(val_loss, 6),
                "val_eer": round(val_eer, 6),
                "calibrated_val_threshold": val_tau,
                "history": history,
            }
            save_checkpoint(model, best_checkpoint_path, meta)

        # Step CosineAnnealingLR after epoch optimization & evaluation loop
        if scheduler is not None:
            scheduler.step()

    best_model, meta_out = load_checkpoint(best_checkpoint_path, device=device)
    val_tau, val_meta = calibrate_siamese_threshold(best_model, val_pairs, device=device)

    return {
        "status": "success",
        "checkpoint_path": str(best_checkpoint_path),
        "best_epoch": meta_out.get("epoch", epochs),
        "best_val_loss": best_val_loss,
        "calibrated_val_threshold": val_tau,
        "history": history,
        "metadata": meta_out
    }
