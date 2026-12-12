import random
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Any, Tuple, Optional

try:
    from config import DEFAULT_SEQUENCE_LENGTH
except ImportError:
    from ..config import DEFAULT_SEQUENCE_LENGTH

try:
    from .features import process_raw_signature_to_sequence
except ImportError:
    from features import process_raw_signature_to_sequence

class OnlineSignatureDataset(Dataset):
    """
    PyTorch Dataset wrapper for dynamic online signature temporal feature matrices.
    
    Each item returns:
    - sequence_tensor: torch.FloatTensor of shape (T, F)
    - metadata: dict containing signatureId, userId, deviceType, etc.
    """

    def __init__(
        self,
        raw_records: List[Dict[str, Any]],
        target_len: int = DEFAULT_SEQUENCE_LENGTH
    ):
        self.target_len = target_len
        self.samples = []
        self.invalid_count = 0

        for record in raw_records:
            try:
                feature_matrix, feature_names, meta = process_raw_signature_to_sequence(
                    record, target_len=target_len
                )
                tensor = torch.tensor(feature_matrix, dtype=torch.float32)
                self.samples.append((tensor, meta, feature_names))
            except Exception as e:
                self.invalid_count += 1

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        tensor, meta, _ = self.samples[idx]
        return tensor, meta

def create_user_splits(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Data Leakage Prevention: Groups signatures by userId and splits USERS (not signatures)
    into Train / Validation / Test sets.
    
    Ensures that signatures from the same individual never appear in both training and test sets,
    preserving strict research evaluation integrity.
    """
    # Group records by user ID
    user_to_records: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        uid = r.get('userId', 'unknown')
        if uid not in user_to_records:
            user_to_records[uid] = []
        user_to_records[uid].append(r)

    user_ids = sorted(list(user_to_records.keys()))
    
    # Deterministic shuffle using seed
    rng = random.Random(seed)
    rng.shuffle(user_ids)

    n_users = len(user_ids)
    n_train = max(1, int(n_users * train_ratio))
    n_val = int(n_users * val_ratio)

    train_users = set(user_ids[:n_train])
    val_users = set(user_ids[n_train:n_train + n_val])
    test_users = set(user_ids[n_train + n_val:])

    train_records = [r for uid in train_users for r in user_to_records[uid]]
    val_records = [r for uid in val_users for r in user_to_records[uid]]
    test_records = [r for uid in test_users for r in user_to_records[uid]]

    return train_records, val_records, test_records
