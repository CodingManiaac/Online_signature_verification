import logging
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

try:
    from .pairs import VerificationPair
    from .metrics import evaluate_verification, compute_eer
except ImportError:
    from pairs import VerificationPair
    from metrics import evaluate_verification, compute_eer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class BaselineVerifier:
    """
    Phase 4 Baseline Verification Distance Mechanism.
    Consumes Phase 3 (100 x 10) feature sequence matrices and computes distance metrics.
    
    NOTE:
    This is a baseline reference model. Final Siamese neural architecture will be implemented
    and empirically evaluated in Phase 5.
    """

    def __init__(self, metric: str = 'euclidean'):
        self.metric = metric
        # Operational threshold calibrated exclusively on validation set
        self.calibrated_threshold: Optional[float] = None
        # Default temporary development threshold (used ONLY if validation set is insufficient)
        self.dev_default_threshold: float = 1.0

    def compute_distance(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """
        Computes normalized distance between two (T, F) feature matrices.
        """
        if seq1 is None or seq2 is None:
            raise ValueError("Feature sequence matrix cannot be None.")

        if seq1.shape != seq2.shape:
            raise ValueError(f"Sequence dimension mismatch: {seq1.shape} vs {seq2.shape}")

        if self.metric == 'euclidean':
            # Mean Squared Error normalized over sequence length T and feature count F
            diff = seq1 - seq2
            dist = float(np.sqrt(np.mean(diff ** 2)))
            return dist
        elif self.metric == 'manhattan':
            diff = np.abs(seq1 - seq2)
            dist = float(np.mean(diff))
            return dist
        elif self.metric == 'cosine':
            # Mean frame-wise cosine distance
            norm1 = np.linalg.norm(seq1, axis=1, keepdims=True) + 1e-8
            norm2 = np.linalg.norm(seq2, axis=1, keepdims=True) + 1e-8
            sim = np.sum((seq1 / norm1) * (seq2 / norm2), axis=1)
            dist = float(np.mean(1.0 - sim))
            return dist
        else:
            raise ValueError(f"Unsupported baseline metric: '{self.metric}'")

    def calibrate_threshold(self, val_pairs: List[VerificationPair]) -> float:
        """
        THRESHOLD CALIBRATION METHODOLOGY:
        Calculates optimal operational threshold tau* exclusively on VALIDATION set pairs.
        The test set is NOT touched during calibration to prevent test set leakage.
        """
        if not val_pairs:
            logger.warning("Validation set is empty. Retaining temporary development default threshold.")
            self.calibrated_threshold = self.dev_default_threshold
            return self.calibrated_threshold

        y_true = []
        distances = []

        for p in val_pairs:
            if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
                dist = self.compute_distance(p.feature_matrix_1, p.feature_matrix_2)
                y_true.append(1 if p.is_match else 0)
                distances.append(dist)

        y_arr = np.array(y_true, dtype=int)
        dist_arr = np.array(distances, dtype=float)

        n_gen = np.sum(y_arr == 1)
        n_forg = np.sum(y_arr == 0)

        if n_gen == 0 or n_forg == 0:
            logger.warning(
                f"Validation set lacks diversity (Genuine={n_gen}, Forged={n_forg}). "
                f"Defaulting to temporary development threshold {self.dev_default_threshold}."
            )
            self.calibrated_threshold = self.dev_default_threshold
            return self.calibrated_threshold

        _, optimal_tau = compute_eer(y_arr, dist_arr)
        self.calibrated_threshold = float(optimal_tau)
        logger.info(f"Calibrated validation threshold tau* = {self.calibrated_threshold:.4f}")
        return self.calibrated_threshold

    def predict(
        self,
        seq1: np.ndarray,
        seq2: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[bool, float]:
        """
        Predicts whether two signatures match based on baseline feature distance.
        """
        tau = threshold if threshold is not None else (self.calibrated_threshold or self.dev_default_threshold)
        dist = self.compute_distance(seq1, seq2)
        is_match = (dist <= tau)
        return is_match, dist

    def evaluate(
        self,
        pairs: List[VerificationPair],
        use_calibrated_threshold: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluates baseline performance over a list of verification pairs.
        """
        if not pairs:
            return {
                "status": "empty_pairs",
                "message": "Zero verification pairs supplied for evaluation.",
                "far": None, "frr": None, "eer": None, "accuracy": None
            }

        y_true = []
        distances = []

        for p in pairs:
            if p.feature_matrix_1 is not None and p.feature_matrix_2 is not None:
                dist = self.compute_distance(p.feature_matrix_1, p.feature_matrix_2)
                y_true.append(1 if p.is_match else 0)
                distances.append(dist)

        eval_threshold = self.calibrated_threshold if use_calibrated_threshold else None
        return evaluate_verification(y_true, distances, threshold=eval_threshold)
