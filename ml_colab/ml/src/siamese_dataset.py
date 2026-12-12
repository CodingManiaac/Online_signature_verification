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


class SiamesePairDataset(Dataset):
    """
    PyTorch Dataset wrapper for Siamese signature verification pair training.
    
    Consumes Phase 4 VerificationPair instances or constructs them from raw signature records.
    Returns:
    - tensor1: torch.FloatTensor of shape (T, F)
    - tensor2: torch.FloatTensor of shape (T, F)
    - label: torch.FloatTensor (1.0 for genuine match, 0.0 for forgery non-match)
    - metadata: dict containing pair identity details
    """

    def __init__(
        self,
        pairs: Optional[List[VerificationPair]] = None,
        records: Optional[List[Dict[str, Any]]] = None,
        target_len: int = DEFAULT_SEQUENCE_LENGTH
    ):
        self.target_len = target_len
        self.samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]] = []
        self.invalid_count = 0

        # Construct pairs if raw records provided instead of pre-built pairs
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
        return self.samples[idx]
