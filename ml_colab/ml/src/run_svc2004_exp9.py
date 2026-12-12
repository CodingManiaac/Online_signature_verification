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


def run_experiment_9():
    print("\n==================================================")
    print("SVC-2004 EXPERIMENT 9: CONTROLLED ABLATION")
    print("SKILLED-FORGERY MINING WITHOUT L2 NORMALIZATION")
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

    # STEP 4: Train Triplet Model WITHOUT L2 Normalization & WITH 50% Skilled-Forgery Negative Mining
    epochs = 30
    batch_size = 64
    lr = 0.001
    margin = 0.5
    embedding_dim = 64
    feature_dim = 11  # 11 Channels including Jerk
    checkpoint_name = "siamese_svc2004_exp9_best.pt"

    print(f"\nStep 4: Training Triplet Siamese CNN for Experiment 9...")
    print(f"   - Epochs: {epochs}, BatchSize: {batch_size}, Fixed LR: {lr}, Margin: {margin}")
    print(f"   - L2 Embedding Normalization: DISABLED (use_l2_norm = False)")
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
        use_l2_norm=False,
        min_skilled_negative_ratio=0.5
    )

    print(f"\nTraining Complete!")
    print(f"   - Best Epoch: {train_results['best_epoch']} / {epochs}")
    print(f"   - Best Val Metric (EER): {train_results['best_val_loss']:.6f}")
    print(f"   - Calibrated Val Threshold (tau*): {train_results['calibrated_val_threshold']:.4f}")

    # Display epoch training history
    print("\nEPOCH TRAINING HISTORY (EXPERIMENT 9):")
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

    # STEP 5: Checkpoint Verification & Reload Check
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
    print(f"   - Sample Embedding L2 Norm: {sample_norm:.6f} (Un-normalized)")
    print(f"   - Checkpoint Metadata L2 Norm Setting: {reloaded_meta.get('use_l2_norm', False)}")
    print(f"   - Checkpoint Metadata Skilled Mining Ratio: {reloaded_meta.get('min_skilled_negative_ratio', 0.0)}")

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

    bd = test_eval.get('breakdown', {})
    gen_bd = bd.get('genuine', {})
    sk_bd = bd.get('skilled_forgery', {})
    rnd_bd = bd.get('random_forgery', {})

    gen_car = gen_bd.get('correct_acceptance_rate', 0.0)
    sk_far = sk_bd.get('far', 0.0)
    rnd_far = rnd_bd.get('far', 0.0)

    print("\n==================================================")
    print("HELD-OUT TEST SET PERFORMANCE EVALUATION (EXPERIMENT 9)")
    print("==================================================")
    print(f"Total Test Pairs:          {test_eval['total_pairs']}")
    print(f"Genuine Pairs:             {test_eval['genuine_pairs']}")
    print(f"Forged Pairs (Total):         {test_eval['forged_pairs']}")
    print(f"Threshold Used (tau*):     {test_eval['threshold_used']:.4f} (Calibrated on Validation Set)")
    print(f"FAR (False Accept Rate):   {test_eval['far'] * 100:.2f}% ({test_eval['far']})")
    print(f"FRR (False Reject Rate):   {test_eval['frr'] * 100:.2f}% ({test_eval['frr']})")
    print(f"EER (Equal Error Rate):    {test_eval['eer'] * 100:.2f}% ({test_eval['eer']})")
    print(f"Overall Accuracy:          {test_eval['accuracy'] * 100:.2f}% ({test_eval['accuracy']})")
    print(f"Genuine Correct Accept:    {gen_car * 100:.2f}% ({gen_car})")
    print(f"Skilled Forgery FAR:       {sk_far * 100:.2f}% ({sk_far})")
    print(f"Random Forgery FAR:        {rnd_far * 100:.2f}% ({rnd_far})")
    print(f"Embedding L2 Norms:        Mean={norm_mean:.4f}, Std={norm_std:.4f}, Min={norm_min:.4f}, Max={norm_max:.4f}")

    # STEP 7: Comparative Ablation Analysis (Exp 5 vs Exp 8 vs Exp 9)
    exp5_ckpt = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    exp8_ckpt = CHECKPOINT_DIR / "siamese_svc2004_exp8_best.pt"

    exp5_meta, exp8_meta = {}, {}
    if exp5_ckpt.exists():
        _, exp5_meta = load_checkpoint(exp5_ckpt)
    if exp8_ckpt.exists():
        _, exp8_meta = load_checkpoint(exp8_ckpt)

    print("\n=================================================================================")
    print("THREE-WAY CONTROLLED ABLATION COMPARISON (EXP 5 vs EXP 8 vs EXP 9)")
    print("=================================================================================")
    print(f"  Metric                      | Exp 5 (Baseline) | Exp 8 (L2 + Skilled) | Exp 9 (No L2 + Skilled)")
    print(f"  ----------------------------+------------------+----------------------+-----------------------")
    print(f"  L2 Normalization            | Disabled         | Enabled              | Disabled")
    print(f"  Skilled Negative Mining     | Standard         | >= 50% Skilled       | >= 50% Skilled")
    print(f"  Best Val Epoch              | {exp5_meta.get('epoch', 'N/A'):16} | {exp8_meta.get('epoch', 'N/A'):20} | {reloaded_meta.get('epoch', 'N/A'):21}")
    print(f"  Best Val EER                | {exp5_meta.get('val_eer', 0.0)*100:15.2f}% | {exp8_meta.get('val_eer', 0.0)*100:19.2f}% | {reloaded_meta.get('val_eer', 0.0)*100:20.2f}%")
    print(f"  Val Threshold (tau*)         | {exp5_meta.get('calibrated_val_threshold', 0.0):16.4f} | {exp8_meta.get('calibrated_val_threshold', 0.0):20.4f} | {reloaded_meta.get('calibrated_val_threshold', 0.0):21.4f}")
    print(f"  Overall Test Accuracy       | 69.32%           | 76.67%               | {test_eval['accuracy'] * 100:20.2f}%")
    print(f"  Test EER                    | 29.85%           | 29.79%               | {test_eval['eer'] * 100:20.2f}%")
    print(f"  Test FAR                    | 31.76%           | 13.59%               | {test_eval['far'] * 100:20.2f}%")
    print(f"  Test FRR                    | 28.03%           | 47.43%               | {test_eval['frr'] * 100:20.2f}%")
    print(f"  Genuine Correct Accept      | 71.97%           | 52.57%               | {gen_car * 100:20.2f}%")
    print(f"  Skilled Forgery FAR         | 36.06%           | 15.25%               | {sk_far * 100:20.2f}%")
    print(f"  Random Forgery FAR          | 7.14%            | 4.11%                | {rnd_far * 100:20.2f}%")
    print("=================================================================================\n")


if __name__ == '__main__':
    run_experiment_9()
