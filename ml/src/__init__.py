"""
Online Signature Verification — Python Preprocessing, Dataset & Baseline Package
"""

from .data_loader import SignatureDataLoader
from .svc2004_loader import SVC2004DataLoader
from .preprocessing import validate_signature, normalize_coordinates, resample_signature
from .features import extract_behavioral_features, process_raw_signature_to_sequence
from .dataset import OnlineSignatureDataset, create_user_splits
from .manifest import ResearchMetadata, ResearchManifest
from .dataset_splits import split_by_user, split_by_session
from .pairs import VerificationPair, generate_verification_pairs
from .metrics import compute_far, compute_frr, compute_eer, compute_accuracy, evaluate_verification
from .baseline import BaselineVerifier
from .siamese_model import SignatureEncoder, SiameseNetwork
from .siamese_dataset import SiamesePairDataset
from .siamese_loss import ContrastiveLoss
from .evaluate_siamese import (
    extract_embedding,
    compute_embedding_distance,
    calibrate_siamese_threshold,
    evaluate_siamese_pairs,
)
from .train_siamese import set_seed, save_checkpoint, load_checkpoint, train_siamese_model
from .dtw import fast_dtw_distance

__all__ = [
    'SignatureDataLoader',
    'SVC2004DataLoader',
    'validate_signature',
    'normalize_coordinates',
    'resample_signature',
    'extract_behavioral_features',
    'process_raw_signature_to_sequence',
    'OnlineSignatureDataset',
    'create_user_splits',
    'ResearchMetadata',
    'ResearchManifest',
    'split_by_user',
    'split_by_session',
    'VerificationPair',
    'generate_verification_pairs',
    'compute_far',
    'compute_frr',
    'compute_eer',
    'compute_accuracy',
    'evaluate_verification',
    'BaselineVerifier',
    'SignatureEncoder',
    'SiameseNetwork',
    'SiamesePairDataset',
    'ContrastiveLoss',
    'extract_embedding',
    'compute_embedding_distance',
    'calibrate_siamese_threshold',
    'evaluate_siamese_pairs',
    'set_seed',
    'save_checkpoint',
    'load_checkpoint',
    'train_siamese_model',
]



