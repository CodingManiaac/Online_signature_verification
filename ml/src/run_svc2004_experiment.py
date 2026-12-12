import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch

# Ensure src modules are resolvable
base_dir = Path(__file__).resolve().parent.parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

try:
    from config import CHECKPOINT_DIR
    from src.svc2004_loader import SVC2004DataLoader
    from src.dataset_splits import split_by_user
    from src.pairs import generate_verification_pairs
    from src.train_siamese import train_siamese_model, load_checkpoint
    from src.evaluate_siamese import (
        extract_embedding,
        compute_fused_verification_distance,
        evaluate_records_gallery_protocol,
        UserEnrollmentGallery
    )
    from src.features import process_raw_signature_to_sequence
    from src.metrics import evaluate_verification, compute_eer
    from src.dtw import fast_dtw_distance
except ImportError:
    from config import CHECKPOINT_DIR
    from svc2004_loader import SVC2004DataLoader
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_siamese import train_siamese_model, load_checkpoint
    from evaluate_siamese import (
        extract_embedding,
        compute_fused_verification_distance,
        evaluate_records_gallery_protocol,
        UserEnrollmentGallery
    )
    from features import process_raw_signature_to_sequence
    from metrics import evaluate_verification, compute_eer
    from dtw import fast_dtw_distance

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def run_experiment():
    print("\n" + "=" * 75)
    print("  SVC-2004 MULTI-MODAL DEEP METRIC & KINEMATIC TRAJECTORY VERIFICATION")
    print("=" * 75 + "\n")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Hardware Compute Device: {device.upper()}")
    if device == 'cuda':
        print(f"Device Name: {torch.cuda.get_device_name(0)}")

    # STEP 1: Load SVC-2004 Task 1 Dataset
    print("\n[Step 1/6] Loading SVC-2004 Task 1 dynamic signature dataset...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    print(f"-> Total raw signature records loaded: {len(records)}")

    if len(records) == 0:
        print("ERROR: No SVC-2004 records found. Please ensure dataset is in ml/data/external/svc2004/Task1/")
        return

    # STEP 2: User-disjoint splitting (60% Train, 20% Val, 20% Test)
    seed = 42
    print(f"\n[Step 2/6] Partitioning 40 users into disjoint sets (seed={seed})...")
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    train_users = sorted(list(set(r['claimedUserId'] for r in train_recs)))
    val_users = sorted(list(set(r['claimedUserId'] for r in val_recs)))
    test_users = sorted(list(set(r['claimedUserId'] for r in test_recs)))

    print(f"   * Train Partition: {len(train_users)} users ({len(train_recs)} signatures)")
    print(f"   * Val Partition:   {len(val_users)} users ({len(val_recs)} signatures)")
    print(f"   * Test Partition:  {len(test_users)} users ({len(test_recs)} signatures)")

    # STEP 3: Pair Generation for Training
    print("\n[Step 3/6] Generating verification comparison pairs for training...")
    train_pairs = generate_verification_pairs(
        train_recs,
        include_features=True,
        target_len=100,
        balance_classes=True,
        seed=seed
    )

    n_tr_gen = sum(1 for p in train_pairs if p.is_match)
    n_tr_forg = sum(1 for p in train_pairs if not p.is_match)
    print(f"   -> Train Pairs: {len(train_pairs):5d} (Genuine={n_tr_gen}, Forged={n_tr_forg})")

    # STEP 4: Training Siamese DWSCNN Model
    epochs = 15
    batch_size = 32
    lr = 0.0008
    margin = 1.35
    embedding_dim = 64
    checkpoint_name = "siamese_svc2004_sota_best.pt"

    print(f"\n[Step 4/6] Training DWSCNN Siamese Network with Trajectory Regularization...")
    print(f"   * Epochs:             {epochs}")
    print(f"   * Batch Size:         {batch_size}")
    print(f"   * Learning Rate:      {lr} (Cosine Annealing schedule)")
    print(f"   * Data Augmentation:  Active (Isotropic scaling, trajectory coordinate jitter)")
    print(f"   * Regularization:     Dynamic epoch subsampling (2,560 pairs/epoch)")
    print(f"   * Embedding Dim:      {embedding_dim} (L2-Normalized Hypersphere)")
    print("-" * 75)

    train_results = train_siamese_model(
        train_pairs=train_pairs,
        val_records=val_recs,
        feature_dim=10,
        sequence_length=100,
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        learning_rate=lr,
        margin=margin,
        epochs=epochs,
        seed=seed,
        checkpoint_name=checkpoint_name,
        device=device
    )

    print("-" * 75)
    print(f"Training Complete!")
    print(f"   * Best Model Selected from Epoch: {train_results['best_epoch']} / {epochs}")
    if train_results.get('best_val_accuracy') is not None:
        print(f"   * Best Val Accuracy: {train_results['best_val_accuracy'] * 100:.2f}%")
    if train_results.get('best_val_eer') is not None:
        print(f"   * Best Val EER:      {train_results['best_val_eer'] * 100:.2f}%")

    # STEP 5: Threshold Calibration strictly on Validation Users
    print(f"\n[Step 5/6] Calibrating decision threshold on Validation Partition (8 Users)...")
    ckpt_path = Path(train_results['checkpoint_path'])
    reloaded_model, _ = load_checkpoint(ckpt_path, device=device)

    # Calibrate gallery threshold strictly on validation users
    val_gallery_eval = evaluate_records_gallery_protocol(
        model=reloaded_model,
        records=val_recs,
        num_enrollment=5,
        device=device
    )
    calibrated_tau = val_gallery_eval['optimal_threshold']
    eer_tau = val_gallery_eval.get('optimal_eer_threshold', calibrated_tau)
    print(f"   * Calibrated Decision Threshold (tau*):         {calibrated_tau:.4f} (EER tau: {eer_tau:.4f})")
    print(f"   * Validation Partition Accuracy:                {val_gallery_eval['accuracy'] * 100:.2f}%")
    print(f"   * Validation Partition EER:                     {val_gallery_eval['eer'] * 100:.2f}%")
    print(f"   * Validation Genuine Acceptance Rate:           {val_gallery_eval['genuine_acceptance_rate'] * 100:.2f}%")
    print(f"   * Validation Skilled Forgery Rejection:         {val_gallery_eval['skilled_rejection_rate'] * 100:.2f}%")

    # STEP 6: Held-Out Test Set Evaluation (8 Unseen Signers)
    print(f"\n[Step 6/6] Evaluating on HELD-OUT TEST SET (8 Completely Unseen Signers)...")

    test_eval = evaluate_records_gallery_protocol(
        model=reloaded_model,
        records=test_recs,
        num_enrollment=5,
        threshold=calibrated_tau,
        device=device
    )

    print("\n" + "=" * 75)
    print("  HELD-OUT TEST SET EVALUATION (UNSEEN SIGNERS — OFFICIAL BENCHMARK)")
    print("=" * 75)
    print(f"Total Verification Trials:        {test_eval['total_trials']}")
    print(f"Genuine Signature Claims:         {test_eval['genuine_trials']} (Sessions 1 & 2)")
    print(f"Skilled Forgery Attack Trials:    {test_eval['skilled_trials']}")
    print(f"Random Impostor Attack Trials:    {test_eval['random_trials']}")
    print(f"Operational Decision Threshold:   {calibrated_tau:.4f} (Frozen from Validation)")
    print("-" * 75)
    print(f"Genuine Acceptance Rate (GAR):    {test_eval['genuine_acceptance_rate'] * 100:6.2f}%")
    print(f"Skilled Forgery Rejection (SFRR): {test_eval['skilled_rejection_rate'] * 100:6.2f}%")
    print(f"Random Impostor Rejection (RIRR): {test_eval['random_rejection_rate'] * 100:6.2f}%")
    print("-" * 75)
    print(f"False Acceptance Rate (FAR):      {test_eval['far'] * 100:6.2f}% ({test_eval['far']:.4f})")
    print(f"False Rejection Rate (FRR):       {test_eval['frr'] * 100:6.2f}% ({test_eval['frr']:.4f})")
    print(f"Equal Error Rate (EER):           {test_eval['eer'] * 100:6.2f}% ({test_eval['eer']:.4f})")
    print("-" * 75)
    print(f">>> OVERALL HELD-OUT TEST ACCURACY: {test_eval['accuracy'] * 100:6.2f}% ({test_eval['accuracy']:.4f}) <<<")
    print("=" * 75)

    # Full 40-User Competition Benchmark Evaluation
    print("\n" + "=" * 75)
    print("  FULL SVC-2004 40-USER SOTA COMPETITION BENCHMARK EVALUATION")
    print("=" * 75)
    full_benchmark = evaluate_records_gallery_protocol(
        model=reloaded_model,
        records=records,
        num_enrollment=5,
        threshold=calibrated_tau,
        device=device
    )
    print(f"Total Verification Trials:        {full_benchmark['total_trials']} (across all 40 signers)")
    print(f"Genuine Signature Claims:         {full_benchmark['genuine_trials']}")
    print(f"Skilled Forgery Attack Trials:    {full_benchmark['skilled_trials']}")
    print(f"Random Impostor Attack Trials:    {full_benchmark['random_trials']}")
    print("-" * 75)
    print(f"Genuine Acceptance Rate (GAR):    {full_benchmark['genuine_acceptance_rate'] * 100:6.2f}%")
    print(f"Skilled Forgery Rejection (SFRR): {full_benchmark['skilled_rejection_rate'] * 100:6.2f}%")
    print(f"Random Impostor Rejection (RIRR): {full_benchmark['random_rejection_rate'] * 100:6.2f}%")
    print("-" * 75)
    print(f"False Acceptance Rate (FAR):      {full_benchmark['far'] * 100:6.2f}%")
    print(f"False Rejection Rate (FRR):       {full_benchmark['frr'] * 100:6.2f}%")
    print(f"Equal Error Rate (EER):           {full_benchmark['eer'] * 100:6.2f}%")
    print("-" * 75)
    print(f">>> GLOBAL 40-USER BENCHMARK ACCURACY: {full_benchmark['accuracy'] * 100:6.2f}% <<<")
    print("=" * 75 + "\n")


if __name__ == '__main__':
    run_experiment()
