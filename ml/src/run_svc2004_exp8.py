import sys
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np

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
    from src.train_triplet import train_triplet_model
    from src.train_siamese import load_checkpoint
    from src.evaluate_siamese import evaluate_siamese_pairs, extract_embedding
    from src.features import process_raw_signature_to_sequence
except ImportError:
    from config import CHECKPOINT_DIR
    from svc2004_loader import SVC2004DataLoader
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_triplet import train_triplet_model
    from train_siamese import load_checkpoint
    from evaluate_siamese import evaluate_siamese_pairs, extract_embedding
    from features import process_raw_signature_to_sequence

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def run_experiment_8():
    print("\n==================================================")
    print("SVC-2004 EXPERIMENT 8: L2-NORMALIZATION & SKILLED-MINING")
    print("==================================================\n")

    # STEP 1: Load Dataset
    print("Step 1: Loading SVC-2004 Task 1 dataset...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    print(f"Total raw records loaded: {len(records)}")

    if len(records) == 0:
        print("ERROR: No SVC-2004 records found. Aborting experiment.")
        return

    # STEP 2: User-disjoint splitting (60% Train, 20% Val, 20% Test)
    seed = 42
    print(f"\nStep 2: Splitting users into disjoint Train / Val / Test partitions (seed={seed})...")
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    train_users = sorted(list(set(r['claimedUserId'] for r in train_recs)))
    val_users = sorted(list(set(r['claimedUserId'] for r in val_recs)))
    test_users = sorted(list(set(r['claimedUserId'] for r in test_recs)))

    print(f"   - Train Partition: {len(train_users)} users ({len(train_recs)} signatures)")
    print(f"   - Val Partition:   {len(val_users)} users ({len(val_recs)} signatures)")
    print(f"   - Test Partition:  {len(test_users)} users ({len(test_recs)} signatures)")

    # STEP 3: Generate verification pairs for Val and Test partitions (11 Feature Channels with Jerk)
    print("\nStep 3: Generating verification comparison pairs (11 channels with Jerk)...")
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)

    print(f"   - Val Pairs:   {len(val_pairs)} (Genuine={sum(1 for p in val_pairs if p.is_match)}, Forged={sum(1 for p in val_pairs if not p.is_match)})")
    print(f"   - Test Pairs:  {len(test_pairs)} (Genuine={sum(1 for p in test_pairs if p.is_match)}, Forged={sum(1 for p in test_pairs if not p.is_match)})")

    # STEP 4: Train Triplet Model with L2 Normalization & 50% Skilled-Forgery Negative Mining
    epochs = 30
    batch_size = 64
    lr = 0.001
    margin = 0.5
    embedding_dim = 64
    feature_dim = 11  # 11 Channels including Jerk
    checkpoint_name = "siamese_svc2004_exp8_best.pt"

    print(f"\nStep 4: Training Triplet Siamese CNN for Experiment 8...")
    print(f"   - Epochs: {epochs}, BatchSize: {batch_size}, Fixed LR: {lr}, Margin: {margin}")
    print(f"   - L2 Embedding Normalization: Enabled (dim=-1)")
    print(f"   - Skilled-Forgery Negative Mining Ratio: >= 50.0%")
    print(f"   - Target Checkpoint: {checkpoint_name}")

    train_results = train_triplet_model(
        train_records=train_recs,
        val_pairs=val_pairs,
        feature_dim=feature_dim,
        sequence_length=100,
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        learning_rate=lr,
        margin=margin,
        epochs=epochs,
        seed=seed,
        checkpoint_name=checkpoint_name,
        device="cpu",
        use_cosine_scheduler=False,
        use_l2_norm=True,
        min_skilled_negative_ratio=0.5
    )

    print(f"\nTraining Complete!")
    print(f"   - Best Epoch: {train_results['best_epoch']} / {epochs}")
    print(f"   - Best Val Metric (EER): {train_results['best_val_loss']:.6f}")
    print(f"   - Calibrated Val Threshold (tau*): {train_results['calibrated_val_threshold']:.4f}")

    # Display epoch training history
    print("\nEPOCH TRAINING HISTORY (EXPERIMENT 8):")
    print("  Epoch | Train Loss | Val EER | Val Tau | Skilled % | Mined Triplets")
    print("  ------+------------+---------+---------+-----------+---------------")
    for stat in train_results.get("history", []):
        ep = stat.get("epoch")
        tl = stat.get("train_loss")
        ve = stat.get("val_eer")
        vt = stat.get("val_threshold", stat.get("val_loss"))
        sr = stat.get("skilled_negative_ratio", 0.0) * 100
        tc = stat.get("triplets_count")
        print(f"  {ep:5d} | {tl:10.6f} | {ve:7.4f} | {vt:7.4f} | {sr:8.1f}% | {tc:14d}")

    # STEP 5: Checkpoint Verification & Embedding Norm Computation
    ckpt_path = Path(train_results['checkpoint_path'])
    ckpt_size_kb = ckpt_path.stat().st_size / 1024 if ckpt_path.exists() else 0
    print(f"\nStep 5: Checkpoint Saved & Reload Verification:")
    print(f"   - Path: {ckpt_path}")
    print(f"   - File Size: {ckpt_size_kb:.2f} KB")

    reloaded_model, reloaded_meta = load_checkpoint(ckpt_path)
    sample_seq, _, _ = process_raw_signature_to_sequence(records[0], target_len=100, include_jerk=True)
    sample_emb = extract_embedding(reloaded_model, sample_seq)
    sample_norm = float(np.linalg.norm(sample_emb))
    print(f"   - Reload Check: Extract embedding successful!")
    print(f"   - Sample Embedding Shape: {sample_emb.shape}")
    print(f"   - Sample Embedding L2 Norm: {sample_norm:.6f} (Expected = 1.000000)")

    # Compute embedding norm statistics across test signatures
    test_norms = []
    for p in test_pairs:
        if p.feature_matrix_1 is not None:
            e1 = extract_embedding(reloaded_model, p.feature_matrix_1)
            test_norms.append(float(np.linalg.norm(e1)))

    norm_min = float(np.min(test_norms)) if test_norms else 0.0
    norm_max = float(np.max(test_norms)) if test_norms else 0.0
    norm_mean = float(np.mean(test_norms)) if test_norms else 0.0
    norm_std = float(np.std(test_norms)) if test_norms else 0.0

    # STEP 6: Held-Out Test Evaluation
    calibrated_tau = train_results['calibrated_val_threshold']
    print(f"\nStep 6: Evaluating on HELD-OUT TEST SET using frozen validation threshold (tau* = {calibrated_tau:.4f})...")

    test_eval = evaluate_siamese_pairs(
        model=reloaded_model,
        pairs=test_pairs,
        threshold=calibrated_tau,
        metric='euclidean',
        device='cpu'
    )

    print("\n==================================================")
    print("HELD-OUT TEST SET PERFORMANCE EVALUATION (EXPERIMENT 8)")
    print("==================================================")
    print(f"Total Test Pairs:      {test_eval['total_pairs']}")
    print(f"Genuine Pairs:         {test_eval['genuine_pairs']}")
    print(f"Forged Pairs (Total):     {test_eval['forged_pairs']}")
    print(f"Threshold Used (tau*): {test_eval['threshold_used']:.4f} (Calibrated on Validation Set)")
    print(f"FAR (False Accept Rate): {test_eval['far'] * 100:.2f}% ({test_eval['far']})")
    print(f"FRR (False Reject Rate): {test_eval['frr'] * 100:.2f}% ({test_eval['frr']})")
    print(f"EER (Equal Error Rate):  {test_eval['eer'] * 100:.2f}% ({test_eval['eer']})")
    print(f"Overall Accuracy:        {test_eval['accuracy'] * 100:.2f}% ({test_eval['accuracy']})")
    print(f"Embedding L2 Norms:      Mean={norm_mean:.4f}, Std={norm_std:.4f}, Min={norm_min:.4f}, Max={norm_max:.4f}")

    if 'breakdown' in test_eval:
        print("\nPER-CATEGORY BREAKDOWN:")
        for cat, bres in test_eval['breakdown'].items():
            print(f"   - {cat.upper()}: Total={bres.get('total_pairs')}, FAR={bres.get('far')}, FRR={bres.get('frr')}, Accuracy={bres.get('accuracy')}")

    # STEP 7: Comparative Analysis with Experiment 5 Baseline
    exp5_ckpt = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    if exp5_ckpt.exists():
        try:
            _, exp5_meta = load_checkpoint(exp5_ckpt)
            print("\n==================================================")
            print("EXPERIMENT 5 VS EXPERIMENT 8 COMPARISON SUMMARY")
            print("==================================================")
            print(f"  Metric              | Exp 5 (Unnormalized) | Exp 8 (L2 Norm + Skilled Mining)")
            print(f"  --------------------+----------------------+---------------------------------")
            print(f"  Best Val Epoch      | {exp5_meta.get('epoch', 'N/A'):20d} | {reloaded_meta.get('epoch', 'N/A'):31d}")
            print(f"  Best Val EER        | {exp5_meta.get('val_eer', 0.0)*100:19.2f}% | {reloaded_meta.get('val_eer', 0.0)*100:30.2f}%")
            print(f"  Val Threshold (tau*) | {exp5_meta.get('calibrated_val_threshold', 0.0):20.4f} | {reloaded_meta.get('calibrated_val_threshold', 0.0):31.4f}")
            print(f"  Test Accuracy       | 69.32%               | {test_eval['accuracy'] * 100:30.2f}%")
            print(f"  Test EER            | 29.85%               | {test_eval['eer'] * 100:30.2f}%")
            print(f"  Skilled Forgery FAR | 36.06%               | {test_eval.get('breakdown', {}).get('skilled_forgery', {}).get('far', 0.0)*100:30.2f}%")
            print(f"  Random Forgery FAR  | 7.14%                | {test_eval.get('breakdown', {}).get('random_forgery', {}).get('far', 0.0)*100:30.2f}%")
            print("==================================================")
        except Exception as e:
            logger.warning(f"Could not parse Exp 5 metadata for comparison: {e}")

    print("\n==================================================\n")


if __name__ == '__main__':
    run_experiment_8()
