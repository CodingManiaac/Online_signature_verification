import random
import logging
from typing import List, Dict, Any, Tuple, Set, Optional

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def split_by_user(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    User-Independent Splitting Utility.
    Groups signatures by claimedUserId/signerUserId and assigns entire user identities
    to Train, Validation, or Test sets.
    
    Prevents signer leakage across partitions (unseen-user evaluation protocol).
    """
    if not records:
        return [], [], []

    # Map records by identity (using claimedUserId or userId fallback)
    user_to_records: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        uid = r.get('claimedUserId') or r.get('userId', 'unknown')
        if uid not in user_to_records:
            user_to_records[uid] = []
        user_to_records[uid].append(r)

    unique_users = sorted(list(user_to_records.keys()))
    n_users = len(unique_users)

    if n_users == 0:
        return [], [], []

    # If dataset has fewer than 3 users, warn and partition gracefully without crashing
    if n_users < 3:
        logger.warning(
            f"Insufficient user diversity for complete 3-way split ({n_users} user(s) available). "
            "Partitioning available signatures into Train / Val / Test based on sample index."
        )
        rng = random.Random(seed)
        shuffled = list(records)
        rng.shuffle(shuffled)
        
        n_tot = len(shuffled)
        n_tr = max(1, int(n_tot * train_ratio))
        n_va = int(n_tot * val_ratio)
        return shuffled[:n_tr], shuffled[n_tr:n_tr + n_va], shuffled[n_tr + n_va:]

    rng = random.Random(seed)
    rng.shuffle(unique_users)

    n_train = max(1, int(n_users * train_ratio))
    n_val = max(1, int(n_users * val_ratio)) if n_users - n_train > 1 else 0

    train_users = set(unique_users[:n_train])
    val_users = set(unique_users[n_train:n_train + n_val])
    test_users = set(unique_users[n_train + n_val:])

    train_records = [r for uid in train_users for r in user_to_records[uid]]
    val_records = [r for uid in val_users for r in user_to_records[uid]]
    test_records = [r for uid in test_users for r in user_to_records[uid]]

    # Audit check for user leakage
    all_train_signers = set(r.get('signerUserId') or r.get('userId') for r in train_records)
    all_test_signers = set(r.get('signerUserId') or r.get('userId') for r in test_records)
    overlap = all_train_signers.intersection(all_test_signers)
    if overlap:
        logger.error(f"Signer leakage detected between Train and Test sets: {overlap}")

    return train_records, val_records, test_records


def split_by_session(
    records: List[Dict[str, Any]],
    train_sessions: List[str] = ['session_1'],
    val_sessions: List[str] = ['session_2'],
    test_sessions: List[str] = ['session_3']
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Session-Aware Splitting Utility for temporal robustness investigation.
    Groups signatures by collectionSession (e.g. Session 1 vs Session 2 vs Session 3).
    """
    train_set = set(train_sessions)
    val_set = set(val_sessions)
    test_set = set(test_sessions)

    train_records = []
    val_records = []
    test_records = []

    for r in records:
        session = r.get('collectionSession', 'session_1')
        if session in train_set:
            train_records.append(r)
        elif session in val_set:
            val_records.append(r)
        elif session in test_set:
            test_records.append(r)
        else:
            # Fallback for unlisted sessions: add to train
            train_records.append(r)

    return train_records, val_records, test_records
