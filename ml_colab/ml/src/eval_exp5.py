import sys
import logging
from pathlib import Path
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
    from src.train_siamese import load_checkpoint
    from src.evaluate_siamese import calibrate_siamese_threshold, evaluate_siamese_pairs, extract_embedding, compute_embedding_distance
    from src.features import process_raw_signature_to_sequence
    from src.metrics import compute_far, compute_frr, compute_eer, compute_accuracy
except ImportError:
    from config import CHECKPOINT_DIR
    from svc2004_loader import SVC2004DataLoader
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_siamese import load_checkpoint
    from evaluate_siamese import calibrate_siamese_threshold, evaluate_siamese_pairs, extract_embedding, compute_embedding_distance
    from features import process_raw_signature_to_sequence
    from metrics import compute_far, compute_frr, compute_eer, compute_accuracy

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def evaluate_experiment_5():
    print("\n==================================================")
    print("EXPERIMENT 5: CHECKPOINT EVALUATION (11 CHANNELS WITH JERK)")
    print("==================================================\n")

    ckpt_path = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    print(f"Step 1: Inspecting checkpoint file: {ckpt_path}")

    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint file {ckpt_path} does not exist!")
        return

    ckpt_size_kb = ckpt_path.stat().st_size / 1024
    print(f"   - File Status: Found ({ckpt_size_kb:.2f} KB)")

    # Load checkpoint without training
    print("\nStep 2: Loading saved model weights and metadata...")
    model, metadata = load_checkpoint(ckpt_path, device='cpu')
    print(f"   - Architecture: {metadata.get('architecture', 'Siamese Network')}")
    print(f"   - Trained Epoch: {metadata.get('epoch')} / {metadata.get('epochs', 30)}")
    print(f"   - Saved Val Metric: {metadata.get('val_loss')}")
    print(f"   - Feature Dim: {metadata.get('feature_dim', 11)}")
    print(f"   - Sequence Length: {metadata.get('sequence_length', 100)}")
    print(f"   - Embedding Dim: {metadata.get('embedding_dim', 64)}")

    # Load dataset & recreate seed-42 splits
    print("\nStep 3: Loading SVC-2004 dataset and recreating seed-42 split...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    print(f"   - Total raw records: {len(records)}")

    seed = 42
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    print("\nStep 4: Generating verification pairs for Val and Test partitions (include_jerk=True)...")
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)

    print(f"   - Val Pairs:   {len(val_pairs)} (Genuine={sum(1 for p in val_pairs if p.is_match)}, Forged={sum(1 for p in val_pairs if not p.is_match)})")
    print(f"   - Test Pairs:  {len(test_pairs)} (Genuine={sum(1 for p in test_pairs if p.is_match)}, Forged={sum(1 for p in test_pairs if not p.is_match)})")

    # Step 5: Validation threshold (use stored tau* or calibrate on val pairs)
    print("\nStep 5: Operational threshold (tau*) on Validation Pairs...")
    val_tau = metadata.get('calibrated_val_threshold')
    if val_tau is None:
        val_tau, _ = calibrate_siamese_threshold(model, val_pairs, metric='euclidean', device='cpu')
    print(f"   - Validation Threshold (tau*): {val_tau:.4f}")

    # Step 6: Held-Out Test Evaluation
    print(f"\nStep 6: Evaluating on HELD-OUT TEST SET using frozen threshold (tau* = {val_tau:.4f})...")
    test_eval = evaluate_siamese_pairs(
        model=model,
        pairs=test_pairs,
        threshold=val_tau,
        metric='euclidean',
        device='cpu'
    )

    print("\n==================================================")
    print("HELD-OUT TEST SET PERFORMANCE EVALUATION (EXPERIMENT 5)")
    print("==================================================")
    print(f"Total Test Pairs:         {test_eval['total_pairs']}")
    print(f"Genuine Pairs:            {test_eval['genuine_pairs']}")
    print(f"Forged Pairs (Total):     {test_eval['forged_pairs']}")
    print(f"Threshold Used (tau*): {test_eval['threshold_used']:.4f} (Calibrated on Validation Set)")
    print(f"--------------------------------------------------")
    print(f"Overall Accuracy:         {test_eval['accuracy'] * 100:.2f}% ({test_eval['accuracy']})")
    print(f"Overall FAR:              {test_eval['far'] * 100:.2f}% ({test_eval['far']})")
    print(f"Overall FRR:              {test_eval['frr'] * 100:.2f}% ({test_eval['frr']})")
    print(f"Equal Error Rate (EER):   {test_eval['eer'] * 100:.2f}% ({test_eval['eer']})")

    if 'breakdown' in test_eval:
        print("\n==================================================")
        print("PER-CATEGORY DETAILED BREAKDOWN")
        print("==================================================")
        bd = test_eval['breakdown']
        if 'genuine' in bd:
            gbd = bd['genuine']
            print(f"GENUINE PAIRS ({gbd['total_pairs']} pairs):")
            print(f"   - Correct Accepts:              {gbd.get('correct_accepts')} / {gbd['total_pairs']}")
            print(f"   - False Rejects:                {gbd.get('false_rejects')} / {gbd['total_pairs']}")
            print(f"   - Correct Acceptance Rate (CAR): {gbd.get('correct_acceptance_rate') * 100:.2f}% ({gbd.get('correct_acceptance_rate')})")
            print(f"   - False Rejection Rate (FRR):    {gbd.get('false_rejection_rate') * 100:.2f}% ({gbd.get('false_rejection_rate')})")
        
        if 'random_forgery' in bd:
            rbd = bd['random_forgery']
            print(f"\nRANDOM FORGERY PAIRS ({rbd['total_pairs']} pairs):")
            print(f"   - False Accepts:                {rbd.get('false_accepts')} / {rbd['total_pairs']}")
            print(f"   - Correct Rejects:              {rbd.get('correct_rejects')} / {rbd['total_pairs']}")
            print(f"   - False Acceptance Rate (FAR):  {rbd.get('false_acceptance_rate') * 100:.2f}% ({rbd.get('false_acceptance_rate')})")
            print(f"   - Correct Rejection Rate (CRR): {rbd.get('correct_rejection_rate') * 100:.2f}% ({rbd.get('correct_rejection_rate')})")

        if 'skilled_forgery' in bd:
            sbd = bd['skilled_forgery']
            print(f"\nSKILLED FORGERY PAIRS ({sbd['total_pairs']} pairs):")
            print(f"   - False Accepts:                {sbd.get('false_accepts')} / {sbd['total_pairs']}")
            print(f"   - Correct Rejects:              {sbd.get('correct_rejects')} / {sbd['total_pairs']}")
            print(f"   - False Acceptance Rate (FAR):  {sbd.get('false_acceptance_rate') * 100:.2f}% ({sbd.get('false_acceptance_rate')})")
            print(f"   - Correct Rejection Rate (CRR): {sbd.get('correct_rejection_rate') * 100:.2f}% ({sbd.get('correct_rejection_rate')})")
    print("==================================================\n")


if __name__ == '__main__':
    evaluate_experiment_5()
