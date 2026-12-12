import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def compute_far(y_true: np.ndarray, y_pred_match: np.ndarray) -> float:
    """
    Computes False Acceptance Rate (FAR):
    Ratio of forged/impostor pairs incorrectly accepted as genuine.
    
    FAR = FP / (FP + TN) = Forged Accepted / Total Forged
    """
    forged_mask = (y_true == 0)
    total_forged = np.sum(forged_mask)
    if total_forged == 0:
        raise ValueError("Cannot compute FAR: Zero forged/impostor pairs in evaluation set.")
    
    false_positives = np.sum((y_pred_match == 1) & forged_mask)
    return float(false_positives / total_forged)


def compute_frr(y_true: np.ndarray, y_pred_match: np.ndarray) -> float:
    """
    Computes False Rejection Rate (FRR):
    Ratio of genuine pairs incorrectly rejected as forged.
    
    FRR = FN / (TP + FN) = Genuine Rejected / Total Genuine
    """
    genuine_mask = (y_true == 1)
    total_genuine = np.sum(genuine_mask)
    if total_genuine == 0:
        raise ValueError("Cannot compute FRR: Zero genuine pairs in evaluation set.")

    false_negatives = np.sum((y_pred_match == 0) & genuine_mask)
    return float(false_negatives / total_genuine)


def compute_accuracy(y_true: np.ndarray, y_pred_match: np.ndarray) -> float:
    """
    Computes Overall Classification Accuracy:
    Ratio of correctly classified verification decisions over total pairs.
    """
    if len(y_true) == 0:
        raise ValueError("Cannot compute Accuracy: Empty evaluation set.")
    return float(np.mean(y_true == y_pred_match))


def compute_eer(y_true: np.ndarray, distances: np.ndarray) -> Tuple[float, float]:
    """
    Computes Equal Error Rate (EER) and corresponding optimal decision distance threshold:
    EER is the point where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
    
    Parameters:
    - y_true: Binary array (1 = genuine match, 0 = forgery mismatch)
    - distances: Array of continuous pairwise distance scores (lower distance = more similar)
    
    Returns:
    - (eer_value, optimal_distance_threshold)
    """
    genuine_mask = (y_true == 1)
    forged_mask = (y_true == 0)

    n_genuine = np.sum(genuine_mask)
    n_forged = np.sum(forged_mask)

    if n_genuine == 0 or n_forged == 0:
        raise ValueError(
            f"Cannot compute EER: Insufficient data diversity (Genuine={n_genuine}, Forged={n_forged})."
        )

    # Sort thresholds over the range of pairwise distances
    sorted_distances = np.sort(np.unique(distances))
    
    best_eer = 1.0
    best_threshold = float(sorted_distances[0]) if len(sorted_distances) > 0 else 0.0
    min_diff = float('inf')

    # Sweep distance thresholds: sample is predicted MATCH if distance <= threshold
    for tau in sorted_distances:
        pred_match = (distances <= tau).astype(int)
        
        far = np.sum((pred_match == 1) & forged_mask) / n_forged
        frr = np.sum((pred_match == 0) & genuine_mask) / n_genuine
        
        diff = abs(far - frr)
        if diff < min_diff:
            min_diff = diff
            best_eer = float((far + frr) / 2.0)
            best_threshold = float(tau)

    return best_eer, best_threshold


def evaluate_verification(
    y_true: List[int],
    distances: List[float],
    threshold: Optional[float] = None
) -> Dict[str, Any]:
    """
    Main evaluation pipeline wrapper.
    Returns metrics dictionary if sufficient data exists, or returns explicit
    insufficient_data notice without fabricating performance metrics.
    """
    y_arr = np.array(y_true, dtype=int)
    dist_arr = np.array(distances, dtype=float)

    n_genuine = int(np.sum(y_arr == 1))
    n_forged = int(np.sum(y_arr == 0))

    if n_genuine == 0 or n_forged == 0:
        return {
            "status": "insufficient_data",
            "message": f"Dataset insufficient for metrics evaluation (Genuine pairs: {n_genuine}, Forged pairs: {n_forged}).",
            "total_pairs": len(y_arr),
            "genuine_pairs": n_genuine,
            "forged_pairs": n_forged,
            "far": None,
            "frr": None,
            "eer": None,
            "accuracy": None,
            "threshold_used": threshold,
        }

    try:
        eer_val, optimal_tau = compute_eer(y_arr, dist_arr)
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "far": None,
            "frr": None,
            "eer": None,
            "accuracy": None,
        }

    eval_tau = threshold if threshold is not None else optimal_tau
    pred_match = (dist_arr <= eval_tau).astype(int)

    far_val = compute_far(y_arr, pred_match)
    frr_val = compute_frr(y_arr, pred_match)
    acc_val = compute_accuracy(y_arr, pred_match)

    return {
        "status": "success",
        "total_pairs": len(y_arr),
        "genuine_pairs": n_genuine,
        "forged_pairs": n_forged,
        "far": round(far_val, 4),
        "frr": round(frr_val, 4),
        "eer": round(eer_val, 4),
        "accuracy": round(acc_val, 4),
        "optimal_threshold": round(optimal_tau, 4),
        "threshold_used": round(eval_tau, 4),
    }
