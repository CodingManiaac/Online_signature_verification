import logging
import numpy as np
import torch
from typing import List, Dict, Any, Tuple, Optional

try:
    from .siamese_model import SiameseNetwork, SignatureEncoder
    from .pairs import VerificationPair
    from .metrics import evaluate_verification, compute_eer
    from .features import process_raw_signature_to_sequence
except ImportError:
    from siamese_model import SiameseNetwork, SignatureEncoder
    from pairs import VerificationPair
    from metrics import evaluate_verification, compute_eer
    from features import process_raw_signature_to_sequence

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def extract_embedding(
    model: torch.nn.Module,
    sequence: np.ndarray,
    device: str = 'cpu'
) -> np.ndarray:
    """
    Inference utility: Converts a single (T, F) signature sequence matrix
    into a learned metric embedding vector.
    """
    model.eval()
    model.to(device)

    if sequence is None:
        raise ValueError("Sequence matrix cannot be None.")

    tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
    
    with torch.no_grad():
        if isinstance(model, SiameseNetwork):
            emb = model.extract_embedding(tensor)
        elif isinstance(model, SignatureEncoder):
            emb = model(tensor)
        else:
            emb = model(tensor)

    return emb.squeeze(0).cpu().numpy()


def compute_embedding_distance(
    emb1: np.ndarray,
    emb2: np.ndarray,
    metric: str = 'euclidean'
) -> float:
    """
    Computes pairwise distance between two learned embedding vectors.
    Supported metrics: 'euclidean', 'cosine'.
    """
    if metric == 'euclidean':
        diff = emb1 - emb2
        return float(np.linalg.norm(diff, ord=2))
    elif metric == 'cosine':
        norm1 = np.linalg.norm(emb1) + 1e-8
        norm2 = np.linalg.norm(emb2) + 1e-8
        cos_sim = np.dot(emb1, emb2) / (norm1 * norm2)
        return float(1.0 - cos_sim)
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Choose 'euclidean' or 'cosine'.")


def calibrate_siamese_threshold(
    model: torch.nn.Module,
    val_pairs: List[VerificationPair],
    metric: str = 'euclidean',
    device: str = 'cpu'
) -> Tuple[float, Dict[str, Any]]:
    """
    Validation-Only Threshold Calibration.
    Calculates optimal threshold tau* strictly on validation set pairs.
    """
    if not val_pairs:
        logger.warning("Validation pair set is empty. Returning default threshold 1.0.")
        return 1.0, {"status": "empty_val_set"}

    y_true = []
    distances = []

    model.eval()
    model.to(device)

    for p in val_pairs:
        if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
            e1 = extract_embedding(model, p.feature_matrix_1, device=device)
            e2 = extract_embedding(model, p.feature_matrix_2, device=device)
            dist = compute_embedding_distance(e1, e2, metric=metric)

            y_true.append(1 if p.is_match else 0)
            distances.append(dist)

    y_arr = np.array(y_true, dtype=int)
    dist_arr = np.array(distances, dtype=float)

    n_gen = np.sum(y_arr == 1)
    n_forg = np.sum(y_arr == 0)

    if n_gen == 0 or n_forg == 0:
        logger.warning(
            f"Validation set lacks pair diversity (Genuine={n_gen}, Forged={n_forg}). "
            "Defaulting to threshold 1.0."
        )
        return 1.0, {"status": "insufficient_val_data", "genuine": n_gen, "forged": n_forg}

    eer_val, optimal_tau = compute_eer(y_arr, dist_arr)
    logger.info(f"Calibrated Siamese Validation Threshold ({metric}) tau* = {optimal_tau:.4f} (Val EER = {eer_val:.4f})")
    
    return float(optimal_tau), {
        "status": "success",
        "optimal_threshold": float(optimal_tau),
        "val_eer": float(eer_val),
        "genuine_pairs": int(n_gen),
        "forged_pairs": int(n_forg)
    }


def evaluate_siamese_pairs(
    model: torch.nn.Module,
    pairs: List[VerificationPair],
    threshold: Optional[float] = None,
    metric: str = 'euclidean',
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    Evaluates Siamese model performance over a list of verification pairs,
    reporting overall performance as well as breakdown by forgery type.
    """
    if not pairs:
        return {
            "status": "empty_pairs",
            "message": "Zero verification pairs provided for evaluation.",
            "far": None, "frr": None, "eer": None, "accuracy": None
        }

    y_true = []
    distances = []

    pair_type_data: Dict[str, Tuple[List[int], List[float]]] = {
        'genuine': ([], []),
        'random_forgery': ([], []),
        'skilled_forgery': ([], [])
    }

    model.eval()
    model.to(device)

    for p in pairs:
        if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
            e1 = extract_embedding(model, p.feature_matrix_1, device=device)
            e2 = extract_embedding(model, p.feature_matrix_2, device=device)
            dist = compute_embedding_distance(e1, e2, metric=metric)

            is_match_val = 1 if p.is_match else 0
            y_true.append(is_match_val)
            distances.append(dist)

            ptype = p.pair_type if p.pair_type in pair_type_data else 'skilled_forgery'
            pair_type_data[ptype][0].append(is_match_val)
            pair_type_data[ptype][1].append(dist)

    overall_res = evaluate_verification(y_true, distances, threshold=threshold)
    eval_tau = threshold if threshold is not None else overall_res.get('threshold_used', 1.0)

    # Category breakdown computation
    breakdown = {}
    for ptype, (yt, dt) in pair_type_data.items():
        if len(yt) == 0:
            continue

        yt_arr = np.array(yt, dtype=int)
        dt_arr = np.array(dt, dtype=float)
        pred_match = (dt_arr <= eval_tau).astype(int)
        total_cat = len(yt_arr)

        if ptype == 'genuine':
            correct_accepts = int(np.sum(pred_match == 1))
            false_rejects = int(np.sum(pred_match == 0))
            car = round(float(correct_accepts / total_cat), 4)
            frr = round(float(false_rejects / total_cat), 4)

            breakdown[ptype] = {
                "status": "success",
                "pair_type": ptype,
                "total_pairs": total_cat,
                "correct_accepts": correct_accepts,
                "false_rejects": false_rejects,
                "correct_acceptance_rate": car,
                "false_rejection_rate": frr,
                "far": 0.0,
                "frr": frr,
                "accuracy": car,
                "threshold_used": round(eval_tau, 4)
            }
        else:
            false_accepts = int(np.sum(pred_match == 1))
            correct_rejects = int(np.sum(pred_match == 0))
            far = round(float(false_accepts / total_cat), 4)
            crr = round(float(correct_rejects / total_cat), 4)

            breakdown[ptype] = {
                "status": "success",
                "pair_type": ptype,
                "total_pairs": total_cat,
                "false_accepts": false_accepts,
                "correct_rejects": correct_rejects,
                "false_acceptance_rate": far,
                "correct_rejection_rate": crr,
                "far": far,
                "frr": 0.0,
                "accuracy": crr,
                "threshold_used": round(eval_tau, 4)
            }

    overall_res['breakdown'] = breakdown
    overall_res['metric_used'] = metric
    return overall_res
