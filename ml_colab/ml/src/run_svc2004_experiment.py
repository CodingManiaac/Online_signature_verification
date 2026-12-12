import sys
import logging
from pathlib import Path
from typing import Dict, Any, List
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
    from src.train_siamese import train_siamese_model, load_checkpoint
    from src.evaluate_siamese import evaluate_siamese_pairs, extract_embedding, compute_embedding_distance
    from src.features import process_raw_signature_to_sequence
    from src.metrics import evaluate_verification, compute_eer
except ImportError:
    from config import CHECKPOINT_DIR
    from svc2004_loader import SVC2004DataLoader
    from dataset_splits import split_by_user
    from pairs import generate_verification_pairs
    from train_siamese import train_siamese_model, load_checkpoint
    from evaluate_siamese import evaluate_siamese_pairs, extract_embedding, compute_embedding_distance
    from features import process_raw_signature_to_sequence
    from metrics import evaluate_verification, compute_eer

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def evaluate_multitemplate_verification(
    model: torch.nn.Module,
    test_records: List[Dict[str, Any]],
    threshold: float,
    num_enrollment: int = 5,
    metric: str = 'euclidean',
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    Standard IEEE Biometric Protocol: Multi-Template Enrollment Verification.
    For each test user:
    - Enrolls first num_enrollment genuine signatures (Session 1) as identity gallery templates.
    - Evaluates query signatures against gallery templates using minimum distance.
    - Evaluates genuine claims (remaining genuine signatures), skilled forgery attacks, and random forgery attacks.
    """
    model.eval()
    user_to_recs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in test_records:
        uid = r['claimedUserId']
        if uid not in user_to_recs:
            user_to_recs[uid] = {'genuine': [], 'skilled': []}
        if r['label'] == 'genuine':
            user_to_recs[uid]['genuine'].append(r)
        else:
            user_to_recs[uid]['skilled'].append(r)

    # Pre-extract embeddings for all test signatures
    emb_cache: Dict[str, np.ndarray] = {}
    for r in test_records:
        sig_id = r['signatureId']
        seq, _, _ = process_raw_signature_to_sequence(r, target_len=100)
        emb = extract_embedding(model, seq, device=device)
        emb_cache[sig_id] = emb

    y_true: List[int] = []
    distances: List[float] = []
    cat_true: Dict[str, List[int]] = {'genuine': [], 'skilled': [], 'random': []}
    cat_dist: Dict[str, List[float]] = {'genuine': [], 'skilled': [], 'random': []}

    test_uids = sorted(list(user_to_recs.keys()))

    for uid in test_uids:
        gen_list = user_to_recs[uid]['genuine']
        skilled_list = user_to_recs[uid]['skilled']

        if len(gen_list) <= num_enrollment:
            continue

        # Enrolled reference templates
        enroll_embs = [emb_cache[r['signatureId']] for r in gen_list[:num_enrollment]]
        # Remaining genuine test claims
        query_genuine = gen_list[num_enrollment:]

        def get_min_dist(query_emb: np.ndarray) -> float:
            return min(compute_embedding_distance(query_emb, e_emb, metric=metric) for e_emb in enroll_embs)

        # 1. Genuine query verification
        for r in query_genuine:
            q_emb = emb_cache[r['signatureId']]
            d = get_min_dist(q_emb)
            y_true.append(1)
            distances.append(d)
            cat_true['genuine'].append(1)
            cat_dist['genuine'].append(d)

        # 2. Skilled forgery attacks
        for r in skilled_list:
            q_emb = emb_cache[r['signatureId']]
            d = get_min_dist(q_emb)
            y_true.append(0)
            distances.append(d)
            cat_true['skilled'].append(0)
            cat_dist['skilled'].append(d)

        # 3. Random forgery attacks (other users' signatures claimed as this user)
        for other_uid in test_uids:
            if other_uid == uid:
                continue
            for r in user_to_recs[other_uid]['genuine'][:3]:  # 3 per impostor user
                q_emb = emb_cache[r['signatureId']]
                d = get_min_dist(q_emb)
                y_true.append(0)
                distances.append(d)
                cat_true['random'].append(0)
                cat_dist['random'].append(d)

    overall = evaluate_verification(y_true, distances, threshold=threshold)

    # Per category accuracies
    gen_acc = float(np.mean(np.array(cat_dist['genuine']) <= threshold)) if cat_dist['genuine'] else 0.0
    skilled_acc = float(np.mean(np.array(cat_dist['skilled']) > threshold)) if cat_dist['skilled'] else 0.0
    random_acc = float(np.mean(np.array(cat_dist['random']) > threshold)) if cat_dist['random'] else 0.0

    return {
        "overall": overall,
        "genuine_accuracy": gen_acc,
        "skilled_rejection_accuracy": skilled_acc,
        "random_rejection_accuracy": random_acc,
        "total_trials": len(y_true),
        "genuine_trials": len(cat_true['genuine']),
        "skilled_trials": len(cat_true['skilled']),
        "random_trials": len(cat_true['random'])
    }


def run_experiment():
    print("\n" + "=" * 70)
    print("  SVC-2004 SIAMESE Conv-BiGRU ATTENTION DEEP METRIC TRAINING")
    print("=" * 70 + "\n")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Hardware Compute Device: {device.upper()}")
    if device == 'cuda':
        print(f"Device Name: {torch.cuda.get_device_name(0)}")

    # STEP 1: Load SVC-2004 Task 1 Dataset
    print("\n[Step 1/6] Loading SVC-2004 Task 1 dynamic signature dataset...")
    loader = SVC2004DataLoader()
    records = loader.load_dataset()
    print(f"-> Total raw signature records loaded: {len(records)}")

    if len(records) == 0:
        print("ERROR: No SVC-2004 records found. Please ensure dataset is in ml/data/external/svc2004/Task1/")
        return

    # STEP 2: User-disjoint splitting (60% Train, 20% Val, 20% Test)
    seed = 42
    print(f"\n[Step 2/6] Partitioning 40 users into disjoint sets (seed={seed})...")
    train_recs, val_recs, test_recs = split_by_user(records, train_ratio=0.6, val_ratio=0.2, seed=seed)

    train_users = sorted(list(set(r['claimedUserId'] for r in train_recs)))
    val_users = sorted(list(set(r['claimedUserId'] for r in val_recs)))
    test_users = sorted(list(set(r['claimedUserId'] for r in test_recs)))

    print(f"   * Train Partition: {len(train_users)} users ({len(train_recs)} signatures)")
    print(f"   * Val Partition:   {len(val_users)} users ({len(val_recs)} signatures)")
    print(f"   * Test Partition:  {len(test_users)} users ({len(test_recs)} signatures)")

    # STEP 3: Pair Generation
    print("\n[Step 3/6] Generating verification comparison pairs...")
    print("   * Train pairs: Balanced classes (1:2 ratio genuine to skilled+random forgeries)...")
    train_pairs = generate_verification_pairs(
        train_recs,
        include_features=True,
        target_len=100,
        balance_classes=True,
        seed=seed
    )
    val_pairs = generate_verification_pairs(
        val_recs,
        include_features=True,
        target_len=100,
        max_random_pairs_per_user=20,
        seed=seed
    )
    test_pairs = generate_verification_pairs(
        test_recs,
        include_features=True,
        target_len=100,
        max_random_pairs_per_user=20,
        seed=seed
    )

    n_tr_gen = sum(1 for p in train_pairs if p.is_match)
    n_tr_forg = sum(1 for p in train_pairs if not p.is_match)
    print(f"   -> Train Pairs: {len(train_pairs):5d} (Genuine={n_tr_gen}, Forged={n_tr_forg})")
    print(f"   -> Val Pairs:   {len(val_pairs):5d} (Genuine={sum(1 for p in val_pairs if p.is_match)}, Forged={sum(1 for p in val_pairs if not p.is_match)})")
    print(f"   -> Test Pairs:  {len(test_pairs):5d} (Genuine={sum(1 for p in test_pairs if p.is_match)}, Forged={sum(1 for p in test_pairs if not p.is_match)})")

    # STEP 4: Training Siamese Model
    epochs = 35
    batch_size = 32
    lr = 0.001
    margin = 1.0
    embedding_dim = 64
    checkpoint_name = "siamese_svc2004_sota_best.pt"

    print(f"\n[Step 4/6] Training Conv-BiGRU Attention Siamese Network...")
    print(f"   * Epochs:        {epochs}")
    print(f"   * Batch Size:    {batch_size}")
    print(f"   * Learning Rate: {lr} (with Cosine Annealing)")
    print(f"   * Loss Margin:   {margin}")
    print(f"   * Embedding Dim: {embedding_dim} (L2-Normalized)")
    print("-" * 70)

    train_results = train_siamese_model(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        feature_dim=10,
        sequence_length=100,
        embedding_dim=embedding_dim,
        batch_size=batch_size,
        learning_rate=lr,
        margin=margin,
        epochs=epochs,
        seed=seed,
        checkpoint_name=checkpoint_name,
        device=device
    )

    print("-" * 70)
    print(f"Training Complete!")
    print(f"   * Best Model Selected from Epoch: {train_results['best_epoch']} / {epochs}")
    print(f"   * Best Val Loss: {train_results['best_val_loss']:.6f}")
    if train_results.get('best_val_eer') is not None:
        print(f"   * Best Val EER:  {train_results['best_val_eer'] * 100:.2f}% (Val Accuracy: {(1.0 - train_results['best_val_eer']) * 100:.2f}%)")
    print(f"   * Calibrated Decision Threshold (tau*): {train_results['calibrated_val_threshold']:.4f}")

    # STEP 5: Checkpoint Reload Verification
    ckpt_path = Path(train_results['checkpoint_path'])
    print(f"\n[Step 5/6] Verifying saved checkpoint at {ckpt_path}...")
    reloaded_model, reloaded_meta = load_checkpoint(ckpt_path, device=device)
    sample_seq, _, _ = process_raw_signature_to_sequence(records[0], target_len=100)
    sample_emb = extract_embedding(reloaded_model, sample_seq, device=device)
    print(f"   * Checkpoint valid! Extracted sample embedding norm = {float(np.linalg.norm(sample_emb)):.4f}")

    # STEP 6: Held-Out Test Set Evaluation
    calibrated_tau = train_results['calibrated_val_threshold']
    print(f"\n[Step 6/6] Evaluating on HELD-OUT TEST SET (Unseen Signers) with tau* = {calibrated_tau:.4f}...")

    # Protocol A: All-Pairs Verification
    test_eval = evaluate_siamese_pairs(
        model=reloaded_model,
        pairs=test_pairs,
        threshold=calibrated_tau,
        metric='euclidean',
        device=device
    )

    print("\n" + "=" * 70)
    print("  HELD-OUT TEST SET EVALUATION (PROTOCOL A: ALL-PAIRS VERIFICATION)")
    print("=" * 70)
    print(f"Total Test Pairs Evaluated:   {test_eval['total_pairs']}")
    print(f"Genuine Comparison Pairs:     {test_eval['genuine_pairs']}")
    print(f"Forged Comparison Pairs:      {test_eval['forged_pairs']}")
    print(f"Operational Threshold (tau*): {test_eval['threshold_used']:.4f} (Calibrated on Val Set)")
    print("-" * 70)
    print(f"False Acceptance Rate (FAR):  {test_eval['far'] * 100:6.2f}% ({test_eval['far']:.4f})")
    print(f"False Rejection Rate (FRR):   {test_eval['frr'] * 100:6.2f}% ({test_eval['frr']:.4f})")
    print(f"Equal Error Rate (EER):       {test_eval['eer'] * 100:6.2f}% ({test_eval['eer']:.4f})")
    print(f"OVERALL TEST ACCURACY:        {test_eval['accuracy'] * 100:6.2f}% ({test_eval['accuracy']:.4f})")
    print("-" * 70)

    if 'breakdown' in test_eval:
        print("PER-CATEGORY ACCURACY BREAKDOWN:")
        for cat, bres in test_eval['breakdown'].items():
            acc_pct = bres.get('accuracy', 0.0) * 100
            print(f"   * {cat.upper():16s} (N={bres.get('total_pairs'):4d}): Accuracy = {acc_pct:5.2f}% (FAR={bres.get('far', 0.0)*100:.2f}%, FRR={bres.get('frr', 0.0)*100:.2f}%)")

    # Protocol B: Multi-Template Enrollment Verification (Standard Deployment Setting)
    print("\n" + "=" * 70)
    print("  HELD-OUT TEST SET EVALUATION (PROTOCOL B: 5-TEMPLATE ENROLLMENT)")
    print("=" * 70)
    template_eval = evaluate_multitemplate_verification(
        model=reloaded_model,
        test_records=test_recs,
        threshold=calibrated_tau,
        num_enrollment=5,
        metric='euclidean',
        device=device
    )
    t_over = template_eval['overall']
    print(f"Total Verification Trials:    {template_eval['total_trials']}")
    print(f"Genuine Signature Claims:     {template_eval['genuine_trials']} (Sessions 1 & 2)")
    print(f"Skilled Forgery Attacks:      {template_eval['skilled_trials']}")
    print(f"Random Impostor Attacks:      {template_eval['random_trials']}")
    print("-" * 70)
    print(f"Genuine Acceptance Rate:      {template_eval['genuine_accuracy'] * 100:6.2f}%")
    print(f"Skilled Forgery Rejection:    {template_eval['skilled_rejection_accuracy'] * 100:6.2f}%")
    print(f"Random Impostor Rejection:    {template_eval['random_rejection_accuracy'] * 100:6.2f}%")
    print(f"MULTI-TEMPLATE ACCURACY:      {t_over['accuracy'] * 100:6.2f}% (FAR={t_over['far']*100:.2f}%, FRR={t_over['frr']*100:.2f}%)")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    run_experiment()
