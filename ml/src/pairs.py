import random
import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Tuple, Optional

try:
    from .features import process_raw_signature_to_sequence
except ImportError:
    from features import process_raw_signature_to_sequence

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VerificationPair:
    """
    Structured pair representation for signature verification comparison.
    """
    pair_id: str
    sig_1_id: str
    sig_2_id: str
    claimed_user_id: str
    signer_1_id: str
    signer_2_id: str
    pair_type: str  # 'genuine', 'random_forgery', 'skilled_forgery'
    is_match: bool  # True if same signer and genuine; False if forgery
    feature_matrix_1: Any = None  # (T, F) sequence matrix or None
    feature_matrix_2: Any = None  # (T, F) sequence matrix or None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop('feature_matrix_1', None)
        d.pop('feature_matrix_2', None)
        return d


def generate_verification_pairs(
    records: List[Dict[str, Any]],
    include_features: bool = True,
    target_len: int = 100,
    max_random_pairs_per_user: Optional[int] = None,
    include_jerk: bool = False,
    balance_classes: bool = False,
    max_skilled_pairs_per_user: Optional[int] = None,
    seed: int = 42
) -> List[VerificationPair]:
    """
    Generates structured verification pair combinations from a collection of raw signature records:
    1. Genuine vs Genuine (Same claimed user, same signer, genuine label) -> Match = True
    2. Genuine vs Skilled Forgery (Target genuine vs imitation attempt signature) -> Match = False
    3. Genuine vs Random Forgery (Target genuine vs another user's genuine signature) -> Match = False
    
    When balance_classes=True:
    Subsamples skilled and random forgery pairs to match genuine pair frequency, preventing
    class imbalance from destabilizing deep metric learning.
    """
    pairs: List[VerificationPair] = []
    rng = random.Random(seed)
    
    # Pre-extract feature sequences if requested
    feature_cache: Dict[str, Any] = {}
    if include_features:
        for r in records:
            sig_id = r.get('signatureId', '')
            try:
                seq, _, _ = process_raw_signature_to_sequence(r, target_len=target_len, include_jerk=include_jerk)
                feature_cache[sig_id] = seq
            except Exception as e:
                logger.warning(f"Failed feature extraction for signature {sig_id}: {e}")

    # Group records by claimed user ID
    user_genuine_map: Dict[str, List[Dict[str, Any]]] = {}
    user_forged_map: Dict[str, List[Dict[str, Any]]] = {}

    for r in records:
        claimed_id = r.get('claimedUserId') or r.get('userId', 'unknown')
        label = r.get('label', 'genuine').lower()

        if label == 'genuine':
            if claimed_id not in user_genuine_map:
                user_genuine_map[claimed_id] = []
            user_genuine_map[claimed_id].append(r)
        else:
            if claimed_id not in user_forged_map:
                user_forged_map[claimed_id] = []
            user_forged_map[claimed_id].append(r)

    pair_counter = 0

    # 1. Genuine Pairs (Genuine vs Genuine for same claimed identity)
    user_genuine_pairs: Dict[str, List[VerificationPair]] = {}
    for claimed_id, gen_records in user_genuine_map.items():
        user_genuine_pairs[claimed_id] = []
        n = len(gen_records)
        for i in range(n):
            for j in range(i + 1, n):
                r1 = gen_records[i]
                r2 = gen_records[j]
                
                pair_counter += 1
                vp = VerificationPair(
                    pair_id=f"pair_{pair_counter:04d}",
                    sig_1_id=r1.get('signatureId', ''),
                    sig_2_id=r2.get('signatureId', ''),
                    claimed_user_id=claimed_id,
                    signer_1_id=r1.get('signerUserId') or r1.get('userId', ''),
                    signer_2_id=r2.get('signerUserId') or r2.get('userId', ''),
                    pair_type='genuine',
                    is_match=True,
                    feature_matrix_1=feature_cache.get(r1.get('signatureId', '')),
                    feature_matrix_2=feature_cache.get(r2.get('signatureId', '')),
                )
                user_genuine_pairs[claimed_id].append(vp)
                pairs.append(vp)

    # 2. Skilled Forgery Pairs (Genuine vs Skilled Forgery against same claimed identity)
    user_skilled_pairs: Dict[str, List[VerificationPair]] = {}
    for claimed_id, forged_records in user_forged_map.items():
        user_skilled_pairs[claimed_id] = []
        gen_records = user_genuine_map.get(claimed_id, [])
        for r_gen in gen_records:
            for r_forg in forged_records:
                forgery_type = r_forg.get('forgeryType', 'skilled').lower()
                pair_counter += 1
                vp = VerificationPair(
                    pair_id=f"pair_{pair_counter:04d}",
                    sig_1_id=r_gen.get('signatureId', ''),
                    sig_2_id=r_forg.get('signatureId', ''),
                    claimed_user_id=claimed_id,
                    signer_1_id=r_gen.get('signerUserId') or r_gen.get('userId', ''),
                    signer_2_id=r_forg.get('signerUserId') or r_forg.get('userId', ''),
                    pair_type='skilled_forgery' if forgery_type == 'skilled' else 'random_forgery',
                    is_match=False,
                    feature_matrix_1=feature_cache.get(r_gen.get('signatureId', '')),
                    feature_matrix_2=feature_cache.get(r_forg.get('signatureId', '')),
                )
                user_skilled_pairs[claimed_id].append(vp)

        # Apply balance or limits
        skilled_list = user_skilled_pairs[claimed_id]
        if balance_classes:
            target_count = len(user_genuine_pairs.get(claimed_id, []))
            if target_count > 0 and len(skilled_list) > target_count:
                rng.shuffle(skilled_list)
                skilled_list = skilled_list[:target_count]
        elif max_skilled_pairs_per_user is not None and len(skilled_list) > max_skilled_pairs_per_user:
            skilled_list = skilled_list[:max_skilled_pairs_per_user]

        pairs.extend(skilled_list)

    # 3. Random Forgery Pairs (Genuine vs Genuine of DIFFERENT claimed identity)
    all_users = sorted(list(user_genuine_map.keys()))
    user_random_pairs: Dict[str, List[VerificationPair]] = {u: [] for u in all_users}

    for i in range(len(all_users)):
        for j in range(i + 1, len(all_users)):
            user_a = all_users[i]
            user_b = all_users[j]
            user_pair_count = 0
            for r_a in user_genuine_map[user_a]:
                for r_b in user_genuine_map[user_b]:
                    if max_random_pairs_per_user is not None and user_pair_count >= max_random_pairs_per_user:
                        break
                    pair_counter += 1
                    user_pair_count += 1
                    vp = VerificationPair(
                        pair_id=f"pair_{pair_counter:04d}",
                        sig_1_id=r_a.get('signatureId', ''),
                        sig_2_id=r_b.get('signatureId', ''),
                        claimed_user_id=user_a,
                        signer_1_id=r_a.get('signerUserId') or r_a.get('userId', ''),
                        signer_2_id=r_b.get('signerUserId') or r_b.get('userId', ''),
                        pair_type='random_forgery',
                        is_match=False,
                        feature_matrix_1=feature_cache.get(r_a.get('signatureId', '')),
                        feature_matrix_2=feature_cache.get(r_b.get('signatureId', '')),
                    )
                    user_random_pairs[user_a].append(vp)

    for u in all_users:
        r_list = user_random_pairs[u]
        if balance_classes:
            target_count = len(user_genuine_pairs.get(u, []))
            if target_count > 0 and len(r_list) > target_count:
                rng.shuffle(r_list)
                r_list = r_list[:target_count]
        pairs.extend(r_list)

    logger.info(f"Generated {len(pairs)} verification pair(s) across {len(user_genuine_map)} user(s) (balanced={balance_classes}).")
    return pairs
