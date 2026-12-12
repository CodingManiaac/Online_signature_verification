import random
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Tuple, Optional

try:
    from config import DEFAULT_SEQUENCE_LENGTH
except ImportError:
    from ..config import DEFAULT_SEQUENCE_LENGTH

try:
    from .pairs import VerificationPair, generate_verification_pairs
    from .features import process_raw_signature_to_sequence
except ImportError:
    from pairs import VerificationPair, generate_verification_pairs
    from features import process_raw_signature_to_sequence


def augment_trajectory(tensor: torch.Tensor) -> torch.Tensor:
    """
    Online signature trajectory data augmentation.
    Preserves biometric motor identity while preventing neural network memorization:
    - Random spatial scaling (0.97 - 1.03)
    - Subtle Gaussian coordinate jitter (sigma = 0.003)
    - Subtle velocity perturbation
    """
    aug = tensor.clone()
    T, F = aug.shape

    # 1. Subtle isotropic coordinate scaling
    scale = random.uniform(0.97, 1.03)
    aug[:, 0] = aug[:, 0] * scale
    aug[:, 1] = aug[:, 1] * scale

    # 2. Add subtle coordinate jitter
    noise = torch.randn((T, 2)) * 0.003
    aug[:, 0] += noise[:, 0]
    aug[:, 1] += noise[:, 1]

    # 3. Subtle velocity noise if channel exists
    if F > 6:
        v_scale = random.uniform(0.96, 1.04)
        aug[:, 6] = aug[:, 6] * v_scale

    return aug


class SiamesePairDataset(Dataset):
    """
    PyTorch Dataset wrapper for Siamese signature verification pair training.
    Supports on-the-fly trajectory data augmentation for regularization.
    """

    def __init__(
        self,
        pairs: Optional[List[VerificationPair]] = None,
        records: Optional[List[Dict[str, Any]]] = None,
        target_len: int = DEFAULT_SEQUENCE_LENGTH,
        augment: bool = False
    ):
        self.target_len = target_len
        self.augment = augment
        self.samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
        self.invalid_count = 0

        if pairs is None and records is not None:
            pairs = generate_verification_pairs(records, include_features=True, target_len=target_len)

        if pairs is None:
            pairs = []

        for p in pairs:
            if p.feature_matrix_1 is None or p.feature_matrix_2 is None:
                self.invalid_count += 1
                continue

            t1 = torch.tensor(p.feature_matrix_1, dtype=torch.float32)
            t2 = torch.tensor(p.feature_matrix_2, dtype=torch.float32)
            label = torch.tensor(1.0 if p.is_match else 0.0, dtype=torch.float32)

            meta = p.to_dict()
            self.samples.append((t1, t2, label, meta))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        t1, t2, label, meta = self.samples[idx]

        if self.augment:
            t1 = augment_trajectory(t1)
            t2 = augment_trajectory(t2)

        return t1, t2, label, meta
