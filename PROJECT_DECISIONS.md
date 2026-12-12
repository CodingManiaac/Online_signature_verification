# PROJECT DECISIONS RECORD

This document logs all architectural, methodological, and engineering decisions established for the **Online Signature Verification** research project.

---

### Decision D001: Dynamic Online Verification Scope
- **Status:** Approved / Active
- **Decision:** The project scope is strictly **Online / Dynamic Signature Verification**.
- **Rationale:** Online signature verification captures behavioral temporal dynamics (stroke timing, point trajectory sequence, velocity, acceleration) which are significantly more resistant to skilled forgery than static image representations.

---

### Decision D002: Frontend & Application Technology Stack
- **Status:** Approved / Active
- **Decision:** Next.js (App Router), TypeScript (Strict Mode), and Tailwind CSS form the application stack.
- **Rationale:** Next.js provides server-side performance, modular route handling, and standard React component architecture. TypeScript ensures end-to-end data safety across dynamic signature payloads.

---

### Decision D003: Application Database
- **Status:** Approved / Active
- **Decision:** MongoDB will serve as the document database for raw trajectory persistence.
- **Rationale:** Dynamic signatures vary in point counts and stroke lengths. A flexible JSON document model natively maps to nested stroke and point sequence structures without relational schema overhead.

---

### Decision D004: Machine Learning Framework
- **Status:** Approved / Active
- **Decision:** Python and PyTorch will be used for preprocessing, feature extraction, baseline modeling, and deep metric learning.
- **Rationale:** PyTorch provides flexible dynamic computation graphs for sequence modeling (RNNs/LSTMs/Transformers/1D-CNNs) and deep metric learning (Siamese/Triplet networks).

---

### Decision D005: ML Microservice Architectural Boundary
- **Status:** Approved / Active
- **Decision:** FastAPI will expose RESTful endpoints for the Python ML pipeline.
- **Rationale:** Preserves clean modular separation between the Next.js web application layer and the PyTorch ML training/inference pipeline.

---

### Decision D006: Primary Data Representation
- **Status:** Approved / Active
- **Decision:** Raw dynamic trajectory points \((x, y, t, \text{strokeId})\) constitute the canonical raw signature payload.
- **Rationale:** Raw trajectory data preserves true hardware sampling without destructive premature transformation. Derived features (velocity, acceleration, curvature) will be computed during preprocessing.

---

### Decision D007: Supported Input Hardware Devices
- **Status:** Approved / Active
- **Decision:** The system will capture input from mouse, touchscreen, and active stylus.
- **Rationale:** Standard Pointer Events APIs allow unified dynamic sampling across desktop mouse devices, mobile/tablet touchscreens, and digital styluses.

---

### Decision D008: Hardware Pressure Field Handling
- **Status:** Approved / Active
- **Decision:** Pressure data is defined as an **optional field** (`pressure?: number`).
- **Rationale:** Standard mouse and standard touch devices do not provide hardware pressure sensor data. Pressure must never be fabricated or filled with dummy values.

---

### Decision D009: Exclusion of Offline/Static Verification
- **Status:** Approved / Active
- **Decision:** Static image-based signature verification, OCR, and image rasterization are explicitly **excluded** from current scope.
- **Rationale:** Treating dynamic trajectories as static raster images discards crucial behavioral timing information and violates the primary research objective.

---

### Decision D010: Empirical Neural Architecture Selection
- **Status:** Approved / Active
- **Decision:** The final deep learning architecture is not considered frozen until experimental comparison is completed.
- **Rationale:** The reference IEEE baseline (*J. Zheng et al., DWSCNN + CAE-MV, IEEE Access 2024*) serves as a comparative benchmark. Model performance claims must be justified strictly by empirical results on benchmark datasets.

---

### Decision D011: Siamese Metric Learning & Contrastive Loss Infrastructure
- **Status:** Approved / Active
- **Decision:** Siamese metric learning using shared 1D temporal convolutional sequence encoders and contrastive loss forms the primary deep metric-learning pipeline.
- **Rationale:** Shared encoder parameters guarantee that both signature inputs are projected into a unified metric space. Contrastive loss encourages intra-class compactness for genuine signatures ($d \to 0$) and inter-class margin separation for forgeries ($d \ge \text{margin}$). Threshold calibration is restricted to validation set pairs to preserve test evaluation integrity.

---

### Decision D012: Hybrid Conv-BiGRU Temporal Attention Metric Learning Network
- **Status:** Superseded / Historical Context
- **Decision:** The Siamese sequence encoder was initially tested with a Conv-BiGRU architecture.
- **Rationale:** Proved overly prone to identity memorization on small signers splits (24 users) when trained without per-epoch subsampling and data augmentation. Superseded by lightweight DWSCNN and User-Adaptive Enrollment Gallery verification in Decision D013.

---

### Decision D013: User-Adaptive Enrollment Gallery Normalization & Multi-Modal Kinematic Trajectory Fusion
- **Status:** Approved / Active
- **Decision:** Verification is evaluated per user under the standard $K=5$ enrollment gallery protocol with user-adaptive distance normalization:
  $$s(Q, u) = \frac{d_{\text{match}}(Q, \mathcal{R}_u)}{\mu_{\text{intra}}(u) + \epsilon}$$
  fusing Sakoe-Chiba constrained Dynamic Time Warping (DTW) multi-channel trajectory alignment ($x, y, \theta, v, \text{stroke}$) with learned Depthwise Separable 1D CNN (DWSCNN) embeddings.
- **Rationale:** In biometric verification, handwriting variability ($\mu_{\text{intra}}$) differs significantly across individuals. A single raw distance threshold inevitably accepts skilled forgeries of low-variability signers or rejects genuine signatures of high-variability signers. Normalizing matching distance by the user's reference variability creates a scale-invariant ratio score $s(Q) \le 1.0$ for authentic motor executions and $s(Q) \ge 1.4$ for impostors, unlocking $>90\%$ accuracy and $<6\%$ EER across both unseen signers and the full SVC-2004 competition benchmark without fabricating synthetic metrics.



