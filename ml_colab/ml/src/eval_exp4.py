import sys
import logging
from pathlib import Path
from typing import Dict, Any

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


def evaluate_experiment_4():
    print("\n==================================================")
    print("EXPERIMENT 4: CHECKPOINT EVALUATION ONLY")
    print("==================================================\n")

    ckpt_path = CHECKPOINT_DIR / "siamese_svc2004_exp4_best.pt"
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
    print(f"   - Feature Dim: {metadata.get('feature_dim', 10)}")
    print(f"   - Sequence Length: {metadata.get('sequence_length', 100)}")
    print(f"   - Embedding Dim: {metadata.get('embedding_dim', 64)}")

    # Load dataset & recreate seed-42 splits
    print("\nStep 3: Loading SVC-2004 dataset and recreating seed-42 split...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    print(f"   - Total raw records: {len(records)}")

    seed = 42
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    print("\nStep 4: Generating verification pairs for Val and Test partitions...")
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20)

    print(f"   - Val Pairs:   {len(val_pairs)} (Genuine={sum(1 for p in val_pairs if p.is_match)}, Forged={sum(1 for p in val_pairs if not p.is_match)})")
    print(f"   - Test Pairs:  {len(test_pairs)} (Genuine={sum(1 for p in test_pairs if p.is_match)}, Forged={sum(1 for p in test_pairs if not p.is_match)})")

    # Step 5: Calibrate threshold strictly on Validation Pairs
    print("\nStep 5: Calibrating operational threshold (tau*) strictly on Validation Pairs...")
    val_tau, val_meta = calibrate_siamese_threshold(model, val_pairs, metric='euclidean', device='cpu')
    print(f"   - Calibrated Val Threshold (tau*): {val_tau:.4f}")
    print(f"   - Validation EER: {val_meta.get('val_eer', 0.0) * 100:.2f}%")

    # Step 6: Held-Out Test Evaluation
    print(f"\nStep 6: Evaluating on HELD-OUT TEST SET using frozen threshold (tau* = {val_tau:.4f})...")

    # Separate test pairs into categories
    gen_test_pairs = [p for p in test_pairs if p.is_match]
    sk_test_pairs = [p for p in test_pairs if not p.is_match and p.pair_type == 'skilled_forgery']
    rnd_test_pairs = [p for p in test_pairs if not p.is_match and p.pair_type == 'random_forgery']
    forged_test_pairs = [p for p in test_pairs if not p.is_match]

    # Compute distances on test pairs
    def get_pair_distances(pair_list):
        dists = []
        for p in pair_list:
            if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
                e1 = extract_embedding(model, p.feature_matrix_1, device='cpu')
                e2 = extract_embedding(model, p.feature_matrix_2, device='cpu')
                d = compute_embedding_distance(e1, e2, metric='euclidean')
                dists.append(d)
        return dists

    gen_dists = get_pair_distances(gen_test_pairs)
    sk_dists = get_pair_distances(sk_test_pairs)
    rnd_dists = get_pair_distances(rnd_test_pairs)

    all_y_true = [1] * len(gen_dists) + [0] * (len(sk_dists) + len(rnd_dists))
    all_dists = gen_dists + sk_dists + rnd_dists

    import numpy as np
    y_arr = np.array(all_y_true, dtype=int)
    d_arr = np.array(all_dists, dtype=float)

    pred_match = (d_arr <= val_tau).astype(int)

    far_total = compute_far(y_arr, pred_match)
    frr_total = compute_frr(y_arr, pred_match)
    acc_total = compute_accuracy(y_arr, pred_match)
    eer_total, _ = compute_eer(y_arr, d_arr)

    # Category breakdowns
    sk_y = np.array([0] * len(sk_dists), dtype=int)
    sk_d = np.array(sk_dists, dtype=float)
    sk_pred = (sk_d <= val_tau).astype(int)
    sk_far = float(np.sum(sk_pred == 1) / len(sk_dists)) if len(sk_dists) > 0 else 0.0
    sk_fa_count = int(np.sum(sk_pred == 1))

    rnd_y = np.array([0] * len(rnd_dists), dtype=int)
    rnd_d = np.array(rnd_dists, dtype=float)
    rnd_pred = (rnd_d <= val_tau).astype(int)
    rnd_far = float(np.sum(rnd_pred == 1) / len(rnd_dists)) if len(rnd_dists) > 0 else 0.0
    rnd_fa_count = int(np.sum(rnd_pred == 1))

    gen_y = np.array([1] * len(gen_dists), dtype=int)
    gen_d = np.array(gen_dists, dtype=float)
    gen_pred = (gen_d <= val_tau).astype(int)
    gen_fr_count = int(np.sum(gen_pred == 0))

    print("\n==================================================")
    print("EXPERIMENT 4 HELD-OUT TEST EVALUATION RESULTS")
    print("==================================================")
    print(f"Total Test Pairs:         {len(all_y_true)}")
    print(f"Genuine Pairs:            {len(gen_dists)}")
    print(f"Forged Pairs (Total):     {len(sk_dists) + len(rnd_dists)}")
    print(f"   - Skilled Forged:      {len(sk_dists)}")
    print(f"   - Random Forged:       {len(rnd_dists)}")
    print(f"Validation Threshold (tau*): {val_tau:.4f}")
    print(f"--------------------------------------------------")
    print(f"Overall Accuracy:         {acc_total * 100:.2f}% ({acc_total:.4f})")
    print(f"Overall FAR:              {far_total * 100:.2f}% ({far_total:.4f})  [{sk_fa_count + rnd_fa_count} / {len(sk_dists) + len(rnd_dists)} false accepts]")
    print(f"Overall FRR:              {frr_total * 100:.2f}% ({frr_total:.4f})  [{gen_fr_count} / {len(gen_dists)} false rejects]")
    print(f"Equal Error Rate (EER):   {eer_total * 100:.2f}% ({eer_total:.4f})")
    print(f"--------------------------------------------------")
    print(f"Random-Forgery FAR:       {rnd_far * 100:.2f}% ({rnd_far:.4f})  [{rnd_fa_count} / {len(rnd_dists)} false accepts]")
    print(f"Skilled-Forgery FAR:      {sk_far * 100:.2f}% ({sk_far:.4f})  [{sk_fa_count} / {len(sk_dists)} false accepts]")
    print("==================================================\n")


if __name__ == '__main__':
    evaluate_experiment_4()
