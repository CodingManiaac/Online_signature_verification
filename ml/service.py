"""
Online Signature Verification — FastAPI ML Service
Provides real-time dynamic trajectory verification, multi-modal kinematic analytics,
and risk assessment using the trained PyTorch Siamese DWSCNN and Sakoe-Chiba DTW.

Run via:
    python ml/service.py
Or:
    uvicorn ml.service:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from contextlib import asynccontextmanager

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure src modules are resolvable
base_dir = Path(__file__).resolve().parent
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))
if str(base_dir / 'src') not in sys.path:
    sys.path.insert(0, str(base_dir / 'src'))

try:
    from config import CHECKPOINT_DIR, DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM
    from src.features import process_raw_signature_to_sequence
    from src.siamese_model import SiameseNetwork, SignatureEncoder
    from src.dtw import fast_dtw_distance
    from src.evaluate_siamese import (
        UserEnrollmentGallery,
        extract_embedding,
        compute_embedding_distance,
        compute_fused_verification_distance,
    )
    from src.train_siamese import load_checkpoint
    from src.svc2004_loader import SVC2004DataLoader
except ImportError:
    from config import CHECKPOINT_DIR, DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM
    from features import process_raw_signature_to_sequence
    from siamese_model import SiameseNetwork, SignatureEncoder
    from dtw import fast_dtw_distance
    from evaluate_siamese import (
        UserEnrollmentGallery,
        extract_embedding,
        compute_embedding_distance,
        compute_fused_verification_distance,
    )
    from train_siamese import load_checkpoint
    from svc2004_loader import SVC2004DataLoader

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger('osv_ml_service')


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Lifecycle event handler: initializes model and caches galleries on startup."""
    initialize_model_and_galleries()
    yield


app = FastAPI(
    title="Online Signature Verification ML Service",
    description="Dynamic Trajectory Biometric Verification & Risk Analytics API",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State Container
class MLState:
    model: Optional[torch.nn.Module] = None
    device: str = 'cpu'
    checkpoint_loaded: bool = False
    checkpoint_exists: bool = False
    checkpoint_error: Optional[str] = None
    checkpoint_name: str = "siamese_svc2004_sota_best.pt"
    operational_threshold: float = 0.7712
    cached_galleries: Dict[str, UserEnrollmentGallery] = {}
    cached_user_records: Dict[str, List[Dict[str, Any]]] = {}

state = MLState()


# =====================================================================
# Pydantic Schemas
# =====================================================================

class SignaturePointModel(BaseModel):
    x: float
    y: float
    timestamp: float
    strokeId: int
    pressure: Optional[float] = None


class SignatureStrokeModel(BaseModel):
    strokeId: int
    points: List[SignaturePointModel]
    startTime: float
    endTime: float


class RawSignatureModel(BaseModel):
    signatureId: str
    userId: str
    deviceType: str
    strokes: List[SignatureStrokeModel]
    totalPoints: int
    durationMs: float
    createdTimestamp: Optional[float] = None
    signerUserId: Optional[str] = None
    claimedUserId: Optional[str] = None
    label: Optional[str] = None
    forgeryType: Optional[str] = None
    collectionSession: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class VerifyRequestModel(BaseModel):
    claimedUserId: str = Field(..., description="Target claimed user identifier")
    querySignature: RawSignatureModel = Field(..., description="Captured query signature trajectory")
    referenceSignatures: Optional[List[RawSignatureModel]] = Field(
        None, description="Optional custom reference enrollment templates"
    )
    operationalThreshold: Optional[float] = Field(
        None, description="Optional threshold override (default: 0.7712)"
    )


class EnrollRequestModel(BaseModel):
    userId: str
    referenceSignatures: List[RawSignatureModel]


# =====================================================================
# Startup & Model Initialization
# =====================================================================

def initialize_model_and_galleries():
    """Loads trained PyTorch DWSCNN model checkpoint and pre-caches SVC-2004 galleries."""
    state.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Initializing ML service on device: {state.device}")

    # 1. Instantiate DWSCNN Architecture
    encoder = SignatureEncoder(
        feature_dim=10,
        sequence_length=DEFAULT_SEQUENCE_LENGTH,
        embedding_dim=EMBEDDING_DIM,
        normalize_embeddings=True,
        dropout=0.35
    )
    state.model = SiameseNetwork(encoder=encoder).to(state.device)

    # 2. Check for trained checkpoint
    ckpt_path = CHECKPOINT_DIR / state.checkpoint_name
    if not ckpt_path.exists():
        # Fallback check for alternate checkpoint names
        fallback_path = CHECKPOINT_DIR / 'siamese_svc2004_best.pt'
        if fallback_path.exists():
            ckpt_path = fallback_path

    if ckpt_path.exists():
        state.checkpoint_exists = True
        try:
            state.model, meta = load_checkpoint(ckpt_path, device=state.device)
            state.checkpoint_loaded = True
            state.checkpoint_error = None
            logger.info(f"Loaded trained Siamese model from: {ckpt_path.name}")
        except Exception as e:
            state.checkpoint_error = str(e)
            logger.warning(f"Could not load checkpoint ({e}). Using initialized architecture.")
    else:
        state.checkpoint_exists = False
        state.checkpoint_error = f"Checkpoint file not found at {ckpt_path}"
        logger.warning(
            f"Checkpoint '{state.checkpoint_name}' not found at {CHECKPOINT_DIR}. "
            "Model running with initialized weights. Download checkpoint from Colab Step 4 to enable peak weights."
        )

    state.model.eval()

    # 3. Pre-load SVC-2004 Task 1 Benchmark Reference Galleries (U1 - U40)
    try:
        loader = SVC2004DataLoader()
        records = loader.load_dataset()
        if records:
            user_to_gen: Dict[str, List[Dict[str, Any]]] = {}
            for r in records:
                if r.get('label') == 'genuine':
                    uid = r['claimedUserId']
                    if uid not in user_to_gen:
                        user_to_gen[uid] = []
                    user_to_gen[uid].append(r)

            for uid, gen_recs in user_to_gen.items():
                if len(gen_recs) >= 5:
                    # Enroll first 5 signatures (Session 1 enrollment protocol)
                    enroll_templates = gen_recs[:5]
                    state.cached_user_records[uid] = enroll_templates
                    state.cached_galleries[uid] = UserEnrollmentGallery(
                        user_id=uid,
                        enrollment_records=enroll_templates,
                        model=state.model,
                        device=state.device
                    )
            logger.info(f"Pre-cached {len(state.cached_galleries)} benchmark user enrollment galleries from SVC-2004.")
    except Exception as e:
        logger.warning(f"SVC-2004 benchmark data pre-cache skipped: {e}")



# =====================================================================
# API Endpoints
# =====================================================================

@app.get("/health")
def health_check():
    """Service diagnostic status and hardware/model configuration."""
    return {
        "status": "online",
        "service": "Online Signature Verification ML Service",
        "device": state.device,
        "checkpointLoaded": state.checkpoint_loaded,
        "checkpointExists": state.checkpoint_exists,
        "checkpointError": state.checkpoint_error,
        "checkpointName": state.checkpoint_name,
        "operationalThreshold": state.operational_threshold,
        "enrolledUsersCount": len(state.cached_galleries),
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/users")
def get_enrolled_users():
    """Returns list of users with available reference enrollment galleries."""
    user_list = []
    for uid, gal in state.cached_galleries.items():
        user_list.append({
            "userId": uid,
            "templateCount": len(gal.templates_seq),
            "intraMean": round(gal.intra_mean, 4),
            "effectiveIntra": round(gal.effective_intra, 4)
        })
    return {
        "success": True,
        "totalUsers": len(user_list),
        "users": sorted(user_list, key=lambda u: u["userId"])
    }


@app.post("/enroll")
def enroll_user_templates(payload: EnrollRequestModel):
    """Dynamically enrolls a new user with supplied reference signatures."""
    if len(payload.referenceSignatures) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 3 genuine reference signatures are required for enrollment."
        )

    raw_records = [sig.dict() for sig in payload.referenceSignatures]
    gallery = UserEnrollmentGallery(
        user_id=payload.userId,
        enrollment_records=raw_records,
        model=state.model,
        device=state.device
    )

    state.cached_galleries[payload.userId] = gallery
    state.cached_user_records[payload.userId] = raw_records

    return {
        "success": True,
        "message": f"Successfully enrolled {len(raw_records)} reference templates for user '{payload.userId}'.",
        "userId": payload.userId,
        "templateCount": len(raw_records),
        "intraMean": round(gallery.intra_mean, 4),
        "effectiveIntra": round(gallery.effective_intra, 4)
    }


@app.post("/verify")
def verify_signature(payload: VerifyRequestModel):
    """
    Verifies a query dynamic signature trajectory against the claimed user's enrolled gallery.
    Performs multi-modal kinematic DTW alignment + DWSCNN deep metric projection.
    Returns complete analytics, risk level assessment, and behavioral dynamics.
    """
    if state.model is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    claimed_uid = payload.claimedUserId
    tau = payload.operationalThreshold if payload.operationalThreshold is not None else state.operational_threshold

    # Determine or construct gallery
    gallery: Optional[UserEnrollmentGallery] = None
    ref_records_list: List[Dict[str, Any]] = []

    if payload.referenceSignatures and len(payload.referenceSignatures) >= 3:
        # Build ad-hoc gallery from supplied reference templates
        ref_records_list = [sig.dict() for sig in payload.referenceSignatures]
        gallery = UserEnrollmentGallery(
            user_id=claimed_uid,
            enrollment_records=ref_records_list,
            model=state.model,
            device=state.device
        )
    elif claimed_uid in state.cached_galleries:
        gallery = state.cached_galleries[claimed_uid]
        ref_records_list = state.cached_user_records.get(claimed_uid, [])
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No enrolled reference templates found for user '{claimed_uid}'. Please enroll at least 3 genuine signatures first or pass referenceSignatures."
        )

    # 1. Preprocess Query Signature to 10-Channel Trajectory Matrix
    raw_query_dict = payload.querySignature.dict()
    try:
        query_seq, _, _ = process_raw_signature_to_sequence(raw_query_dict, target_len=DEFAULT_SEQUENCE_LENGTH)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to preprocess query trajectory: {str(e)}"
        )

    # 2. Extract DWSCNN Deep Metric Embedding (64-D)
    query_emb = extract_embedding(state.model, query_seq, device=state.device)

    # 3. Perform 1-Nearest Neighbor Matching across Gallery
    dists = []
    emb_dists = []
    dtw_dists = []

    for e_emb, e_seq in zip(gallery.templates_emb, gallery.templates_seq):
        base_d = compute_embedding_distance(query_emb, e_emb, metric='euclidean')
        dtw_d = fast_dtw_distance(query_seq, e_seq, window_ratio=0.20, include_global_dynamics=True)
        fused_d = 0.35 * base_d + 0.65 * (dtw_d * 2.5)

        dists.append(fused_d)
        emb_dists.append(base_d)
        dtw_dists.append(dtw_d)

    best_idx = int(np.argmin(dists))
    match_dist = float(dists[best_idx])
    best_emb_dist = float(emb_dists[best_idx])
    best_dtw_dist = float(dtw_dists[best_idx])

    # 4. User-Adaptive Ratio Score Calculation
    normalized_score = float(match_dist / gallery.effective_intra)
    is_genuine = bool(normalized_score <= tau)

    # 5. Decision Confidence Score (%)
    if is_genuine:
        # Distance below threshold: higher margin = higher confidence
        margin = max(0.0, min(1.0, 1.0 - (normalized_score / max(tau, 0.01))))
        confidence = round(50.0 + 50.0 * margin, 2)
    else:
        # Distance above threshold: higher excess = higher forgery confidence
        excess = max(0.0, min(1.0, (normalized_score - tau) / max(tau, 0.01)))
        confidence = round(50.0 + 50.0 * excess, 2)

    # 6. Biometric Risk Assessment Tier
    if normalized_score <= 0.60:
        risk_level = "LOW"
        risk_description = "High behavioral trajectory and timing concordance with enrolled genuine templates."
    elif normalized_score <= tau:
        risk_level = "MEDIUM"
        risk_description = "Acceptable genuine variation within calibrated multi-session motor tolerance."
    elif normalized_score <= 1.05:
        risk_level = "HIGH"
        risk_description = "Kinematic and speed deviations detected. Probable skilled forgery or unnatural hesitation."
    else:
        risk_level = "CRITICAL"
        risk_description = "Severe spatial, speed, and temporal divergence from authentic handwriting baseline."

    # 7. Multi-Modal Kinematic Dynamics & Fluency Analytics
    q_dur = float(raw_query_dict.get('durationMs', 0.0))
    q_strokes = len(raw_query_dict.get('strokes', []))
    q_points = int(raw_query_dict.get('totalPoints', 0))

    ref_durs = [float(r.get('durationMs', 0.0)) for r in ref_records_list if r.get('durationMs')]
    ref_mean_dur = float(np.mean(ref_durs)) if ref_durs else q_dur
    dur_ratio = round(q_dur / max(ref_mean_dur, 1.0), 3)

    ref_strokes_arr = [len(r.get('strokes', [])) for r in ref_records_list]
    ref_mean_strokes = round(float(np.mean(ref_strokes_arr)), 1) if ref_strokes_arr else q_strokes

    ref_points_arr = [int(r.get('totalPoints', 0)) for r in ref_records_list]
    ref_mean_points = round(float(np.mean(ref_points_arr)), 1) if ref_points_arr else q_points

    # Motor Fluency Score (0 - 100%): based on velocity and acceleration consistency
    q_acc = float(np.mean(np.abs(query_seq[:, 7]))) if query_seq.shape[1] > 7 else 0.0
    fluency_factor = max(0.0, min(1.0, 1.0 - abs(np.log(max(dur_ratio, 0.1)))))
    fluency_score = round(fluency_factor * 100.0, 1)

    closest_ref_rec = ref_records_list[best_idx] if best_idx < len(ref_records_list) else None
    closest_ref_id = closest_ref_rec.get('signatureId', f"ref_template_{best_idx + 1}") if closest_ref_rec else None

    return {
        "success": True,
        "result": {
            "isGenuine": is_genuine,
            "verdict": "AUTHENTIC" if is_genuine else "FORGERY",
            "confidence": confidence,
            "riskLevel": risk_level,
            "riskDescription": risk_description,
            "claimedUserId": claimed_uid,
            "signatureId": raw_query_dict.get('signatureId', 'query_attempt'),
            "deviceType": raw_query_dict.get('deviceType', 'unknown'),
            "verifiedAt": datetime.utcnow().isoformat(),
            "analytics": {
                "matchDistance": round(match_dist, 4),
                "intraMean": round(gallery.intra_mean, 4),
                "effectiveIntra": round(gallery.effective_intra, 4),
                "normalizedScore": round(normalized_score, 4),
                "thresholdUsed": round(tau, 4),
                "confidence": confidence,
                "embeddingDistance": round(best_emb_dist, 4),
                "dtwDistance": round(best_dtw_dist, 4),
                "queryDurationMs": round(q_dur, 1),
                "referenceDurationMs": round(ref_mean_dur, 1),
                "durationRatio": dur_ratio,
                "queryStrokeCount": q_strokes,
                "referenceStrokeCount": ref_mean_strokes,
                "queryPointCount": q_points,
                "referencePointCount": ref_mean_points,
                "fluencyScore": fluency_score,
                "closestReferenceId": closest_ref_id,
                "enrolledTemplateCount": len(gallery.templates_seq)
            },
            "closestReferenceSignature": closest_ref_rec
        }
    }


if __name__ == '__main__':
    port = int(os.getenv('PORT', '8000'))
    logger.info(f"Starting OSV FastAPI verification server on http://0.0.0.0:{port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
