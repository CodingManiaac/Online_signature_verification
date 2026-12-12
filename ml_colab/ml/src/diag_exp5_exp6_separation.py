import sys
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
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
        "count": float(len(arr)),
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
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = np.std(arr1, ddof=1), np.std(arr2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return float((np.mean(arr2) - np.mean(arr1)) / s_pooled) if s_pooled > 1e-8 else 0.0


def evaluate_checkpoint_diagnostics(ckpt_name: str, exp_label: str, val_pairs, test_pairs):
    ckpt_path = CHECKPOINT_DIR / ckpt_name
    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint file {ckpt_path} not found.")
        return None

    model, meta = load_checkpoint(ckpt_path, device='cpu')

    print(f"\n==================================================")
    print(f"DIAGNOSTIC ANALYSIS FOR {exp_label.upper()}")
    print(f"Checkpoint: {ckpt_name}")
    print(f"Best Epoch: {meta.get('epoch', 'N/A')}, Val Loss/EER: {meta.get('val_loss', 'N/A')}")
    print(f"Val Threshold tau*: {meta.get('calibrated_val_threshold', 'N/A')}")
    print(f"==================================================")

    def extract_pair_metrics(pair_list):
        gen_d, sk_d, rnd_d = [], [], []
        gen_norms, sk_norms, rnd_norms = [], [], []

        for p in pair_list:
            if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
                e1 = extract_embedding(model, p.feature_matrix_1, device='cpu')
                e2 = extract_embedding(model, p.feature_matrix_2, device='cpu')
                d = compute_embedding_distance(e1, e2, metric='euclidean')

                n1 = float(np.linalg.norm(e1))
                n2 = float(np.linalg.norm(e2))

                if p.is_match:
                    gen_d.append(d)
                    gen_norms.extend([n1, n2])
                elif p.pair_type == 'skilled_forgery':
                    sk_d.append(d)
                    gen_norms.append(n1)
                    sk_norms.append(n2)
                else:
                    rnd_d.append(d)
                    gen_norms.append(n1)
                    rnd_norms.append(n2)

        return (
            np.array(gen_d), np.array(sk_d), np.array(rnd_d),
            np.array(gen_norms), np.array(sk_norms), np.array(rnd_norms)
        )

    t_gen_d, t_sk_d, t_rnd_d, t_gen_n, t_sk_n, t_rnd_n = extract_pair_metrics(test_pairs)

    # 1. EMBEDDING DISTANCE DISTRIBUTIONS (TEST SET)
    print("\n1. TEST SET PAIRWISE DISTANCE DISTRIBUTIONS:")
    t_gen_s = compute_stats(t_gen_d)
    t_sk_s = compute_stats(t_sk_d)
    t_rnd_s = compute_stats(t_rnd_d)

    print(f"  Category            | Count | Min    | Q1 (25%) | Median | Q3 (75%) | Max    | Mean   | Std")
    print(f"  --------------------+-------+--------+----------+--------+----------+--------+--------+-------")
    for cname, st in [("Genuine Pairs", t_gen_s), ("Skilled Forgery", t_sk_s), ("Random Forgery", t_rnd_s)]:
        print(f"  {cname:19s} | {int(st['count']):5d} | {st['min']:6.4f} | {st['q1']:8.4f} | {st['median']:6.4f} | {st['q3']:8.4f} | {st['max']:6.4f} | {st['mean']:6.4f} | {st['std']:6.4f}")

    # 2. EMBEDDING VECTOR NORM DISTRIBUTIONS
    print("\n2. EMBEDDING VECTOR NORM DISTRIBUTIONS ||e||_2:")
    n_gen_s = compute_stats(t_gen_n)
    n_sk_s = compute_stats(t_sk_n)
    n_rnd_s = compute_stats(t_rnd_n)

    print(f"  Category            | Min    | Q1 (25%) | Median | Q3 (75%) | Max    | Mean   | Std")
    print(f"  --------------------+--------+----------+--------+----------+--------+--------+-------")
    for cname, st in [("Genuine Signatures", n_gen_s), ("Skilled Forgeries", n_sk_s), ("Random Forgeries", n_rnd_s)]:
        print(f"  {cname:19s} | {st['min']:6.4f} | {st['q1']:8.4f} | {st['median']:6.4f} | {st['q3']:8.4f} | {st['max']:6.4f} | {st['mean']:6.4f} | {st['std']:6.4f}")

    # 3. GENUINE VS SKILLED SEPARATION ANALYSIS
    cohens_d = compute_cohens_d(t_gen_d, t_sk_d)
    gen_exceed_sk_q1 = float(np.sum(t_gen_d > t_sk_s['q1']) / len(t_gen_d)) * 100
    sk_below_gen_q3 = float(np.sum(t_sk_d < t_gen_s['q3']) / len(t_sk_d)) * 100
    median_diff = t_sk_s['median'] - t_gen_s['median']

    print("\n3. GENUINE VS SKILLED FORGERY SEPARATION METRICS:")
    print(f"   - Median Distance Difference (Skilled - Genuine): {median_diff:+.4f}")
    print(f"   - Cohen's d Effect Size:                         {cohens_d:.4f} standard deviations")
    print(f"   - Genuine Distances > Skilled Q1 ({t_sk_s['q1']:.4f}):       {gen_exceed_sk_q1:.2f}% of Genuine pairs")
    print(f"   - Skilled Distances < Genuine Q3 ({t_gen_s['q3']:.4f}):       {sk_below_gen_q3:.2f}% of Skilled pairs")

    # 4. DIAGNOSTIC THRESHOLD SWEEP (TEST SET)
    val_tau = float(meta.get('calibrated_val_threshold', 0.6856))
    print(f"\n4. DIAGNOSTIC THRESHOLD SWEEP (Validation tau* = {val_tau:.4f}):")
    print("  tau     | Test FAR  | Test FRR  | Test Acc  | Skilled FAR | Random FAR")
    print("  --------+-----------+-----------+-----------+-------------+-----------")

    sweep_taus = sorted(list(set([0.30, 0.40, 0.50, 0.60, 0.70, round(val_tau, 4), 0.80, 0.90, 1.00, 1.10, 1.20])))
    for tau in sweep_taus:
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

    return {
        "exp_label": exp_label,
        "best_epoch": meta.get('epoch', 'N/A'),
        "val_tau": val_tau,
        "gen_s": t_gen_s,
        "sk_s": t_sk_s,
        "rnd_s": t_rnd_s,
        "cohens_d": cohens_d,
        "median_diff": median_diff
    }


def run_embedding_separation_diagnostics():
    print("\n==================================================")
    print("EXPERIMENT 7: EMBEDDING SEPARATION DIAGNOSTIC")
    print("==================================================\n")

    print("Step 1: Loading SVC-2004 Task 1 dataset...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    if not records:
        print("ERROR: Could not load dataset records.")
        return

    print("Step 2: Recreating seed-42 user-disjoint split...")
    seed = 42
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    print("Step 3: Generating 11-channel verification comparison pairs (Val & Test)...")
    val_pairs = generate_verification_pairs(val_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)
    test_pairs = generate_verification_pairs(test_recs, include_features=True, target_len=100, max_random_pairs_per_user=20, include_jerk=True)

    print(f"   - Val Pairs:  {len(val_pairs)}")
    print(f"   - Test Pairs: {len(test_pairs)} (Genuine={sum(1 for p in test_pairs if p.is_match)}, Skilled={sum(1 for p in test_pairs if p.pair_type == 'skilled_forgery')}, Random={sum(1 for p in test_pairs if p.pair_type == 'random_forgery')})")

    # Evaluate Experiment 5 Checkpoint
    res_exp5 = evaluate_checkpoint_diagnostics("siamese_svc2004_exp5_best.pt", "Experiment 5 (Fixed LR)", val_pairs, test_pairs)

    # Evaluate Experiment 6 Checkpoint
    res_exp6 = evaluate_checkpoint_diagnostics("siamese_svc2004_exp6_best.pt", "Experiment 6 (Cosine LR)", val_pairs, test_pairs)

    print("\n==================================================")
    print("COMPARATIVE EMBEDDING SEPARATION SUMMARY")
    print("==================================================")
    print("  Metric                           | Exp 5 (Fixed LR) | Exp 6 (Cosine LR)")
    print("  ---------------------------------+------------------+------------------")
    if res_exp5 and res_exp6:
        print(f"  Best Epoch                       | {res_exp5['best_epoch']:16} | {res_exp6['best_epoch']:16}")
        print(f"  Calibrated Val Threshold tau*    | {res_exp5['val_tau']:16.4f} | {res_exp6['val_tau']:16.4f}")
        print(f"  Genuine Median Distance          | {res_exp5['gen_s']['median']:16.4f} | {res_exp6['gen_s']['median']:16.4f}")
        print(f"  Skilled Forgery Median Distance  | {res_exp5['sk_s']['median']:16.4f} | {res_exp6['sk_s']['median']:16.4f}")
        print(f"  Random Forgery Median Distance   | {res_exp5['rnd_s']['median']:16.4f} | {res_exp6['rnd_s']['median']:16.4f}")
        print(f"  Median Separation (Skilled-Gen)  | {res_exp5['median_diff']:16.4f} | {res_exp6['median_diff']:16.4f}")
        print(f"  Cohen's d Effect Size            | {res_exp5['cohens_d']:16.4f} | {res_exp6['cohens_d']:16.4f}")
    print("==================================================\n")


if __name__ == '__main__':
    run_embedding_separation_diagnostics()
