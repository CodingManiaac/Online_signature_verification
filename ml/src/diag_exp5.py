import sys
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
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
    from src.evaluate_siamese import extract_embedding, compute_embedding_distance, calibrate_siamese_threshold
    from src.metrics import compute_far, compute_frr, compute_eer, compute_accuracy
except ImportError:
    from config import CHECKPOINT_DIR
    from svc2004_loader import SVC2004DataLoader
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_siamese import load_checkpoint
    from evaluate_siamese import extract_embedding, compute_embedding_distance, calibrate_siamese_threshold
    from metrics import compute_far, compute_frr, compute_eer, compute_accuracy

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def compute_stats(arr: np.ndarray) -> Dict[str, float]:
    if len(arr) == 0:
        return {}
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "count": len(arr),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
    }


def compute_cohens_d(arr1: np.ndarray, arr2: np.ndarray) -> float:
    n1, n2 = len(arr1), len(arr2)
    s1, s2 = np.std(arr1, ddof=1), np.std(arr2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return float((np.mean(arr2) - np.mean(arr1)) / s_pooled) if s_pooled > 1e-8 else 0.0


def run_experiment_5_diagnostics():
    print("\n==================================================")
    print("EXPERIMENT 5: COMPREHENSIVE DIAGNOSTIC ANALYSIS")
    print("==================================================\n")

    ckpt_path = CHECKPOINT_DIR / "siamese_svc2004_exp5_best.pt"
    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint file {ckpt_path} not found.")
        return

    model, meta = load_checkpoint(ckpt_path, device='cpu')

    print("Step 1: Loading dataset & recreating seed-42 user-disjoint split...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()

    seed = 42
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    print("Step 2: Generating 11-channel verification pairs (Val and Test)...")
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)

    def extract_pair_distances(pair_list):
        gen_d, sk_d, rnd_d = [], [], []
        for p in pair_list:
            if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
                e1 = extract_embedding(model, p.feature_matrix_1, device='cpu')
                e2 = extract_embedding(model, p.feature_matrix_2, device='cpu')
                d = compute_embedding_distance(e1, e2, metric='euclidean')
                if p.is_match:
                    gen_d.append(d)
                elif p.pair_type == 'skilled_forgery':
                    sk_d.append(d)
                else:
                    rnd_d.append(d)
        return np.array(gen_d), np.array(sk_d), np.array(rnd_d)

    print("Step 3: Calculating embedding distances for Val and Test partitions...")
    v_gen_d, v_sk_d, v_rnd_d = extract_pair_distances(val_pairs)
    t_gen_d, t_sk_d, t_rnd_d = extract_pair_distances(test_pairs)

    # 4 & 5. DISTANCE SUMMARY PER CATEGORY (TEST SET)
    print("\n==================================================")
    print("TEST SET DISTANCE DISTRIBUTIONS (5,280 PAIRS)")
    print("==================================================")
    t_gen_s = compute_stats(t_gen_d)
    t_sk_s = compute_stats(t_sk_d)
    t_rnd_s = compute_stats(t_rnd_d)

    for cat_name, st in [("Genuine Pairs", t_gen_s), ("Skilled Forgery Pairs", t_sk_s), ("Random Forgery Pairs", t_rnd_s)]:
        print(f"\n{cat_name.upper()} (Count={st['count']}):")
        print(f"   - Min:     {st['min']:.4f}")
        print(f"   - Q1 (25%):{st['q1']:.4f}")
        print(f"   - Median:  {st['median']:.4f}")
        print(f"   - Q3 (75%):{st['q3']:.4f}")
        print(f"   - Max:     {st['max']:.4f}")
        print(f"   - Mean:    {st['mean']:.4f}")
        print(f"   - Std:     {st['std']:.4f}")

    # 6. OVERLAP STATISTIC (GENUINE VS SKILLED FORGERY)
    cohens_d = compute_cohens_d(t_gen_d, t_sk_d)
    gen_exceed_sk_q1 = float(np.sum(t_gen_d > t_sk_s['q1']) / len(t_gen_d)) * 100
    sk_below_gen_q3 = float(np.sum(t_sk_d < t_gen_s['q3']) / len(t_sk_d)) * 100

    print("\n==================================================")
    print("GENUINE VS SKILLED FORGERY OVERLAP STATISTICAL ANALYSIS")
    print("==================================================")
    print(f"1. Cohen's d Effect Size (Separation): {cohens_d:.4f} standard deviations")
    print(f"2. Genuine Distances > Skilled Q1 ({t_sk_s['q1']:.4f}): {gen_exceed_sk_q1:.2f}% of Genuine pairs")
    print(f"3. Skilled Distances < Genuine Q3 ({t_gen_s['q3']:.4f}): {sk_below_gen_q3:.2f}% of Skilled pairs")

    # 7. FAR & FRR SWEEP CURVES (FROZEN VAL THRESHOLD TAU* = 0.6856)
    val_tau = meta.get('calibrated_val_threshold', 0.6856)
    print(f"\n==================================================")
    print(f"THRESHOLD SWEEP ANALYSIS (Calibrated Val tau* = {val_tau:.4f})")
    print("==================================================")
    print("  tau     | Test FAR  | Test FRR  | Test Acc  | Skilled FAR | Random FAR")
    print("  --------+-----------+-----------+-----------+-------------+-----------")

    sweep_taus = [0.30, 0.40, 0.50, 0.60, val_tau, 0.70, 0.80, 0.90, 1.00]
    for tau in sorted(list(set(sweep_taus))):
        is_calib = " (tau*)" if abs(tau - val_tau) < 1e-4 else ""
        pred_gen_match = (t_gen_d <= tau)
        pred_sk_match = (t_sk_d <= tau)
        pred_rnd_match = (t_rnd_d <= tau)

        t_frr = float(np.sum(~pred_gen_match) / len(t_gen_d))
        t_sk_far = float(np.sum(pred_sk_match) / len(t_sk_d))
        t_rnd_far = float(np.sum(pred_rnd_match) / len(t_rnd_d))
        t_far = float((np.sum(pred_sk_match) + np.sum(pred_rnd_match)) / (len(t_sk_d) + len(t_rnd_d)))

        total_correct = np.sum(pred_gen_match) + np.sum(~pred_sk_match) + np.sum(~pred_rnd_match)
        t_acc = float(total_correct / (len(t_gen_d) + len(t_sk_d) + len(t_rnd_d)))

        print(f"  {tau:.4f}{is_calib:7s} | {t_far*100:6.2f}%   | {t_frr*100:6.2f}%   | {t_acc*100:6.2f}%   | {t_sk_far*100:8.2f}%   | {t_rnd_far*100:7.2f}%")

    # 8. VALIDATION VS TEST DISTRIBUTION COMPARISON
    v_gen_s = compute_stats(v_gen_d)
    v_sk_s = compute_stats(v_sk_d)

    print("\n==================================================")
    print("VALIDATION VS TEST DISTRIBUTION COMPARISON")
    print("==================================================")
    print(f"Genuine Mean:  Val={v_gen_s['mean']:.4f}, Test={t_gen_s['mean']:.4f} (Diff = {t_gen_s['mean'] - v_gen_s['mean']:+.4f})")
    print(f"Genuine Std:   Val={v_gen_s['std']:.4f}, Test={t_gen_s['std']:.4f}")
    print(f"Skilled Mean:  Val={v_sk_s['mean']:.4f}, Test={t_sk_s['mean']:.4f} (Diff = {t_sk_s['mean'] - v_sk_s['mean']:+.4f})")
    print(f"Skilled Std:   Val={v_sk_s['std']:.4f}, Test={t_sk_s['std']:.4f}")
    print("==================================================\n")


if __name__ == '__main__':
    run_experiment_5_diagnostics()
