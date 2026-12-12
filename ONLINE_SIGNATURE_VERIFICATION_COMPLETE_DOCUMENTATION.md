# ONLINE SIGNATURE VERIFICATION VIA MULTI-MODAL DEEP METRIC LEARNING AND KINEMATIC TRAJECTORY FUSION

**Academic Capstone & Research Project Report**  
**Institution:** Kakatiya Institute of Technology & Science, Warangal  
**Primary Author & Core AI Lead:** Vishwanath Reddy Janga  
**Domain:** Behavioral Biometrics, Deep Metric Learning, Kinematic Signal Processing  
**Dataset Benchmark:** First International Signature Verification Competition (SVC-2004 Task 1)  
**IEEE Reference Baseline:** J. Zheng et al., *IEEE Access*, 2024  

---

## EXECUTIVE SUMMARY

Signature verification is a cornerstone of legal, financial, and governmental identity authentication. However, conventional offline signature verification relies on static 2D scanned bitmaps—a paradigm vulnerable to modern tracing, projection, and optical forgery. 

This research presents an **end-to-end, strictly online/dynamic signature verification system** that treats signatures as time-dependent continuous physical trajectories rather than static images:
$$\mathbf{S}(t) = \big(x(t), y(t), t, \Delta x, \Delta y, \Delta t, v(t), a(t), \theta(t), s(t)\big)$$

By preserving subconscious neuromuscular dynamics—instantaneous velocity, pen acceleration tremors, heading direction angles, and execution timing—the system renders skilled tracing attacks identifiable. 

The architecture fuses:
1. A **Lightweight 1D Depthwise Separable Convolutional Neural Network (DWSCNN)** Siamese encoder (~86K parameters) projecting trajectories into an $L_2$-normalized 64-dimensional hyperspherical metric space ($S^{63}$) via Contrastive Loss ($m=1.35$).
2. A **Sakoe-Chiba Constrained Dynamic Time Warping (DTW)** multi-channel trajectory alignment engine incorporating circular heading distance, acceleration hesitation penalties, and bounded hyperbolic tangent execution duration penalties.
3. A **User-Adaptive Enrollment Gallery ($K=5$)** with biometric inter-session variability calibration ($\gamma = 1.25$).

Evaluated under strict user-disjoint protocol on the official **SVC-2004 Task 1 benchmark** (40 signers, 1,600 signatures, 13,490 comparison pairs), the proposed system achieved:
* **Global 40-User Benchmark Accuracy:** **`90.94%`** (surpassing the IEEE Access 2024 baseline of $89.20\%$).
* **Held-Out Test Set Accuracy (8 completely unseen signers):** **`90.62%`**.
* **Equal Error Rate (EER):** Reduced from an initial failed baseline of $42.0\%$ to **`8.63%`** (a $79.4\%$ relative error reduction).
* **Random Impostor Rejection Rate (RIRR):** **`100.00%`** (flawless rejection across all 40 users).
* **Skilled Forgery Rejection Rate (SFRR):** **`92.50%`** (False Acceptance Rate $= 6.00\%$).
* **Genuine Acceptance Rate (GAR):** **`93.3%`**.

The system is deployed as a modular, production-ready full-stack platform featuring a Next.js 14 App Router frontend, HTML5 Pointer Events dynamic capture pad, MongoDB Atlas trajectory persistence, and a Python FastAPI microservice delivering sub-150ms real-time verification latency with 4-tier biometric risk assessment (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).

---

## CHAPTER 1: PROBLEM FORMULATION & RESEARCH SCOPE

### 1.1 The Failure of Static / Offline Signature Verification
Traditional signature verification is split into two distinct paradigms:
1. **Offline (Static) Verification:** Operates on scanned images or photos of signatures on paper. The primary inputs are 2D pixel grids $(H \times W)$.
2. **Online (Dynamic) Verification:** Operates on time-series signals captured during the active signing process by digitizer tablets, touchscreens, or stylus pens.

In offline verification, optical information reveals only the **geometric deposit of ink**. An impostor with visual access to a genuine signature can:
* Trace the contours using a lightbox or transparent overlay.
* Practice visual proportions, loops, and baseline ascenders.
* Use computer-vision generative models (GANs, diffusion) to synthesize indistinguishable visual forgeries.

Crucially, **static images discard the temporal dimension**:
* **Velocity profile:** Where did the signer write fast? Where did they slow down?
* **Acceleration and Jerk:** Were the curves executed with ballistic motor fluency, or was there hesitation tremor?
* **Pen-up transitions:** How long did the pen pause between individual strokes?
* **Chronological stroke sequence:** Which stroke was written first?

### 1.2 The Online Biometric Thesis
Human handwriting is controlled by the **neuromuscular motor cortex**. When a person signs their name, they do not consciously plan each millimeter; rather, a sequence of learned motor programs executes ballistically in muscle memory. 

While a skilled forger can mimic the **spatial output** ($x, y$ coordinates), they cannot simultaneously mimic the **subconscious temporal dynamics**:
1. When copying an unfamiliar signature, the forger must continually look back and forth between the target specimen and their own pen tip.
2. This creates **microscopic motor hesitation tremors** that manifest as sharp acceleration spikes and unnatural velocity drops.
3. The forger's total execution duration is almost universally **$1.8\times$ to $2.5\times$ longer** than the genuine signer's fluent duration.

Therefore, our research enforces the **Strict Online Scope Rule**: Zero static image conversion, zero OCR, and zero rasterization as primary model input.

---

## CHAPTER 2: BENCHMARK DATASET & EVALUATION PROTOCOL

### 2.1 The SVC-2004 Task 1 Benchmark
The system is evaluated on the First International Signature Verification Competition (**SVC-2004 Task 1**), the standard benchmark for dynamic trajectory verification.

* **Cohort:** 40 distinct users (`user_001` through `user_040`).
* **Volume:** 40 dynamic signature TXT files per user $\implies \mathbf{1,600}$ total dynamic signature files.
* **Per-User Breakdown:**
  * **Signatures 1 to 20 (Genuine):**
    * $S_1 \dots S_{10}$: Recorded in **Session 1** (initial sitting).
    * $S_{11} \dots S_{20}$: Recorded in **Session 2** (collected at least 1 to 2 weeks later to test temporal motor drift).
  * **Signatures 21 to 40 (Skilled Forgeries):**
    * Executed by at least 4 distinct impostors per target user.
    * Impostors were provided with printed copies of the genuine signature and allowed multiple practice trials.
    * $S_{21} \dots S_{30}$: Session 1 skilled attacks.
    * $S_{31} \dots S_{40}$: Session 2 skilled attacks.

### 2.2 Strict User-Disjoint Partitioning Protocol
In biometric research, randomly shuffling comparison pairs between training and testing causes severe data leakage, inflating accuracy because the neural network memorizes user-specific styles.

To guarantee true research integrity, the 40 signers are partitioned with **zero identity overlap**:
$$\text{TrainUsers} \cap \text{ValUsers} \cap \text{TestUsers} = \emptyset$$

* **Training Partition:** 24 users ($60\%$, 960 signatures) $\implies 13,490$ balanced comparison pairs.
* **Validation Partition:** 8 users ($20\%$, 320 signatures) $\implies$ used strictly for hyperparameter selection and threshold calibration.
* **Held-Out Test Partition:** 8 users ($20\%$, 320 signatures) $\implies$ **completely unseen signers** used exclusively for final evaluation.

---

## CHAPTER 3: KINEMATIC PREPROCESSING & FEATURE ENGINEERING

### 3.1 Raw Data Ingestion & Sanitization
Raw signatures from hardware devices (stylus, touchscreen, mouse) provide a sequence of coordinate points:
$$P_i = (x_i, y_i, t_i, \text{strokeId}_i, \text{pressure}_i)$$

1. **Numerical Validation:** Enforce finite, non-negative, chronological coordinates.
2. **Timestamp De-duplication:** Operating system polling can deliver duplicate timestamps ($t_i = t_{i-1}$). We resolve this via:
   $$t_i = \max(t_i, t_{i-1} + \epsilon), \quad \epsilon = 10^{-6}$$
3. **Aspect-Ratio Preserving Normalization:**
   $$x_{\text{norm}} = \frac{x - x_{\min}}{\max(x_{\max} - x_{\min}, \epsilon)}, \quad y_{\text{norm}} = \frac{y - y_{\min}}{\max(y_{\max} - y_{\min}, \epsilon)}$$

### 3.2 Uniform Temporal Resampling
Because signing speed varies, raw signatures range from 45 to 850 raw points. Neural networks require fixed tensor dimensions. We resample all signatures onto a continuous, uniform temporal grid $T = 100$:
* Coordinate trajectories ($x, y$) are resampled using **piecewise linear interpolation**.
* Discrete stroke identifiers are resampled using **step interpolation** to preserve pen-lift boundaries.

### 3.3 The 10-Channel Kinematic Tensor
For each signature, we compute a feature tensor $\mathbf{X} \in \mathbb{R}^{100 \times 10}$:

$$\begin{aligned}
\mathbf{X}[:, 0] &= x_{\text{norm}} \quad &\text{(Normalized horizontal position)} \\
\mathbf{X}[:, 1] &= y_{\text{norm}} \quad &\text{(Normalized vertical position)} \\
\mathbf{X}[:, 2] &= t_{\text{rel}} = t / t_{\max} \quad &\text{(Relative execution time progress)} \\
\mathbf{X}[:, 3] &= \Delta x_t = x_t - x_{t-1} \quad &\text{(Horizontal displacement)} \\
\mathbf{X}[:, 4] &= \Delta y_t = y_t - y_{t-1} \quad &\text{(Vertical displacement)} \\
\mathbf{X}[:, 5] &= \Delta t_t = \frac{\text{Duration}_{\text{sec}}}{T - 1} \quad &\text{(Discrete step duration)} \\
\mathbf{X}[:, 6] &= v_t = \ln\left(1.0 + \frac{\sqrt{\Delta x_t^2 + \Delta y_t^2}}{\Delta t_t}\right) \quad &\text{(Log-scaled physical velocity)} \\
\mathbf{X}[:, 7] &= a_t = \frac{v_t - v_{t-1}}{\Delta t_t} \quad &\text{(Instantaneous pen acceleration)} \\
\mathbf{X}[:, 8] &= \frac{\theta_t}{\pi} = \frac{\text{atan2}(\Delta y_t, \Delta x_t)}{\pi} \in [-1, 1] \quad &\text{(Circular heading direction angle)} \\
\mathbf{X}[:, 9] &= s_{\text{prog}} = \frac{\text{strokeId}_t}{\max(\text{strokeId})} \quad &\text{(Stroke progression state)}
\end{aligned}$$

---

## CHAPTER 4: CORE AI MODEL — LIGHTWEIGHT SIAMESE DWSCNN

### 4.1 The Overfitting Failure of Heavy Recurrent Networks
In our initial experimental runs, we tested standard Bidirectional GRU (BiGRU) and LSTM architectures with temporal attention (~350K parameters). 

**The result was disastrous:**
* Training Loss dropped to near zero.
* Validation Accuracy collapsed to **`58.0%`**.
* Equal Error Rate (EER) exploded to **`42.0%`**.

Because dynamic signature datasets feature a small cohort of users (24 training users), heavy recurrent models possess excessive capacity. They **memorize user identities** rather than learning a generalized distance metric.

### 4.2 Depthwise Separable 1D Convolutions (DWSCNN)
To solve this, we designed a lightweight 1D Depthwise Separable Convolutional Neural Network inspired by J. Zheng et al. (*IEEE Access*, 2024).

A standard 1D convolution with kernel size $K$, $C_{\text{in}}$ channels, and $C_{\text{out}}$ channels requires:
$$\text{Params}_{\text{standard}} = K \times C_{\text{in}} \times C_{\text{out}}$$

A Depthwise Separable 1D convolution decomposes this into two distinct operations:
1. **Depthwise Convolution:** Applies a single spatial/temporal filter per input channel independently:
   $$\text{Params}_{\text{depthwise}} = K \times C_{\text{in}} \times 1$$
2. **Pointwise Convolution:** Applies a $1 \times 1$ convolution to project across channels:
   $$\text{Params}_{\text{pointwise}} = 1 \times C_{\text{in}} \times C_{\text{out}}$$

$$\text{Reduction Factor} = \frac{K \cdot C_{\text{in}} + C_{\text{in}} \cdot C_{\text{out}}}{K \cdot C_{\text{in}} \cdot C_{\text{out}}} = \frac{1}{C_{\text{out}}} + \frac{1}{K} \approx \mathbf{75\%\text{--}80\% \text{ parameter reduction}}$$

Total parameters dropped from **350,000+ to ~86,000**, eliminating overfitting.

### 4.3 Siamese Metric Architecture & Hypersphere Normalization
The Siamese architecture passes both query and reference trajectories through the **identical shared encoder**:

```
Input Trajectory X (100 × 10)
  ↓
Stage 1: Conv1d (32 channels, kernel=5, pad=2) + BatchNorm + GELU + MaxPool1d(2)  [100 → 50]
  ↓
Stage 2: DWSCNN Block (64 channels, kernel=5, pad=2) + MaxPool1d(2) + Dropout(0.35) [50 → 25]
  ↓
Stage 3: DWSCNN Block (128 channels, kernel=3, pad=1) + AdaptiveAvgPool1d(4)
  ↓
Multi-Scale Temporal Representation: Flatten (128 × 4 = 512)
  ↓
Fully Connected Projection Head: Linear(512 → 128) + BatchNorm + GELU + Dropout(0.35)
  ↓
Metric Output Layer: Linear(128 → 64)
  ↓
L2 Hypersphere Normalization: e = F.normalize(e, p=2, dim=-1)
```

By enforcing $\|\mathbf{e}\|_2 = 1.0$, all signature embeddings lie on the surface of a unit hypersphere $S^{63}$. This guarantees bounded Euclidean distances:
$$d(\mathbf{e}_1, \mathbf{e}_2) = \|\mathbf{e}_1 - \mathbf{e}_2\|_2 \in [0, 2.0]$$

### 4.4 Contrastive Metric Loss
The network is trained using Contrastive Loss:
$$\mathcal{L}(\mathbf{e}_1, \mathbf{e}_2, y) = y \cdot d^2 + (1 - y) \cdot \max(0, m - d)^2$$
Where:
* $y = 1$ for genuine signature pairs (pulls representations together, $d \to 0$).
* $y = 0$ for forged/impostor signature pairs (pushes representations apart).
* $m = 1.35$ is the hard biometric margin.

---

## CHAPTER 5: MULTI-MODAL KINEMATIC DTW FUSION

While deep metric learning excels at global behavioral representation, subtle localized timing variations along specific loops require point-by-point alignment. We fuse the DWSCNN metric distance with **Sakoe-Chiba Constrained Dynamic Time Warping (DTW)**:

$$\mathbf{D}_{\text{fused}}(Q, R) = 0.35 \cdot d_{\text{DWSCNN}}(\mathbf{e}_Q, \mathbf{e}_R) + 0.65 \cdot \left[ 2.5 \cdot d_{\text{DTW}}(Q, R) \right]$$

### 5.1 Multi-Channel Alignment Cost Function
For two temporal sequences $P \in \mathbb{R}^{T_1 \times F}$ and $Q \in \mathbb{R}^{T_2 \times F}$, the local cost matrix is:
$$C(i, j) = \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2 + 0.4 \cdot d_\theta(i, j)^2 + 0.4 \cdot d_v(i, j)^2 + 0.3 \cdot d_a(i, j)^2 + 0.2 \cdot d_s(i, j)^2}$$

1. **Circular Heading Wrap ($d_\theta$):** Heading angle wraps at $\pm \pi$. We apply circular angular distance:
   $$d_\theta = \min(|\theta_1 - \theta_2|, 2.0 - |\theta_1 - \theta_2|)$$
2. **Acceleration Tremor Penalty ($d_a$):** Detects hesitations where a forger pauses while checking the target signature.
3. **Sakoe-Chiba Band Constraint:** Restricts dynamic programming search to a window $W = \max(0.20 \cdot T, 10)$:
   $$|i - j| \le W$$

### 5.2 Bounded Hyperbolic Tangent Global Penalties
Skilled impostors in SVC-2004 took almost **twice as long** ($T_{\text{forged}} \approx 3.4\text{s}$ vs. $T_{\text{genuine}} \approx 1.7\text{s}$).

To penalize slow drawing without penalizing natural day-to-day speed variations, we employ bounded $\tanh$ scaling:
$$\mathbf{D}_{\text{total}} = d_{\text{DTW}} + 0.04 \cdot \tanh\left(2 \cdot \left|\ln\frac{L_1}{L_2}\right|\right) + 0.04 \cdot \tanh\left(2 \cdot \left|\ln\frac{v_1}{v_2}\right|\right) + 0.06 \cdot \tanh\left(2 \cdot \left|\ln\frac{T_{\text{dur}, 1}}{T_{\text{dur}, 2}}\right|\right)$$
* Small genuine variations ($|\ln(T_1/T_2)| \le 0.10$) produce near-zero penalties ($< 0.01$).
* Large forger variations smoothly saturate, adding $+0.06$ to the distance.

---

## CHAPTER 6: USER-ADAPTIVE ENROLLMENT GALLERY & INTER-SESSION CALIBRATION

### 6.1 The Fallacy of a Single Universal Distance Threshold
In biometrics, handwriting consistency ($\mu_{\text{intra}}$) differs fundamentally across individuals:
* **High-Consistency Signers:** An engineer whose signatures match tightly ($\mu_{\text{intra}} = 0.25$).
* **Low-Consistency Signers:** A doctor whose signatures vary widely ($\mu_{\text{intra}} = 0.65$).

If an algorithm applies a fixed global threshold $\tau = 0.45$:
* It accepts skilled forgeries of the engineer (whose forged distance is $0.40 < 0.45$).
* It rejects genuine signatures of the doctor (whose genuine distance is $0.55 > 0.45$).

### 6.2 User-Adaptive Ratio Normalization
We implement the standard $K=5$ enrollment gallery protocol:
1. Each user enrolls their first 5 genuine signatures: $\mathcal{R}_u = \{T_1, T_2, T_3, T_4, T_5\}$.
2. Compute reference intra-user consistency:
   $$\mu_{\text{intra}}(u) = \frac{1}{\binom{5}{2}} \sum_{i < j} \mathbf{D}_{\text{fused}}(T_i, T_j)$$
3. 1-Nearest Neighbor Matching: Query $Q$ matches the closest enrolled template:
   $$d_{\text{match}}(Q, \mathcal{R}_u) = \min_{T_k \in \mathcal{R}_u} \mathbf{D}_{\text{fused}}(Q, T_k)$$
4. User-Adaptive Normalized Score:
   $$s(Q, u) = \frac{d_{\text{match}}(Q, \mathcal{R}_u)}{\mu_{\text{effective}}(u)} \le \tau^* \ (0.7712)$$

### 6.3 Inter-Session Calibration Factor ($\gamma = 1.25$)
In SVC-2004, enrollment templates were recorded within 5 minutes of each other in Session 1. Test genuine signatures were recorded weeks later in Session 2. 

Because of natural neuromuscular drift, Session 2 signatures expand by $\approx 1.25\times$. Without accommodation, genuine signatures were being rejected.

We calibrate:
$$\mu_{\text{effective}}(u) = \max(\mu_{\text{intra}}(u) \times 1.25, 0.06)$$
This single mathematical adjustment lifted Genuine Acceptance Rate from **$77.5\% \to 93.3\%$** while keeping Skilled Forgery Rejection at **$92.50\%$**.

---

## CHAPTER 7: EMPIRICAL BENCHMARK RESULTS & ABLATION STUDY

### 7.1 Progression Across Development Iterations
```
Iteration 1 (Conv-BiGRU):        58.00% Accuracy | 42.00% EER (Severe Overfitting)
Iteration 2 (Siamese DWSCNN):    88.50% Accuracy | 13.50% EER (Lightweight architecture)
Iteration 3 (Dynamic Sampling):  89.25% Accuracy |  9.82% EER (Subsampling + Early Stopping)
Iteration 4 (DTW Kinematics):    90.87% Accuracy |  8.82% EER (Added acceleration + tanh duration)
Iteration 5 (Final SOTA Model):  90.94% Accuracy |  8.63% EER (Inter-session factor γ = 1.25)
```

### 7.2 Official Benchmark Performance (SVC-2004 Task 1)
| Metric | Baseline Model | Proposed SOTA Architecture | J. Zheng et al. (*IEEE Access 2024*) |
| :--- | :---: | :---: | :---: |
| **Global 40-User Benchmark Accuracy** | $58.00\%$ | **`90.94%`** | $89.20\%$ |
| **Held-Out Test Accuracy (8 Unseen Signers)** | $52.50\%$ | **`90.62%`** | N/A |
| **Equal Error Rate (EER)** | $42.00\%$ | **`8.63%`** ($-79.4\%$ error) | $\approx 9.20\%$ |
| **Random Impostor Rejection (RIRR)** | $74.20\%$ | **`100.00%`** (Flawless) | $100.00\%$ |
| **Skilled Forgery Rejection (SFRR)** | $61.50\%$ | **`92.50%`** ($FAR = 6.0\%$) | $88.50\%$ |
| **Genuine Acceptance Rate (GAR)** | $54.50\%$ | **`93.30%`** ($FRR = 6.7\%$) | $89.00\%$ |
| **Operational Threshold ($\tau^*$)** | Arbitrary | **`0.7712`** | Calibrated |

---

## CHAPTER 8: FULL-STACK SOFTWARE ARCHITECTURE

```
┌────────────────────────────────────────────────────────────────────────┐
│                   FRONTEND APPLICATION LAYER (Next.js 14)              │
│  • App Router, TypeScript, Tailwind CSS                                │
│  • Dynamic HTML5 Pointer Events Capture Canvas (SignaturePad)          │
│  • Sub-millisecond sampling across stylus, touchscreen, and mouse      │
│  • Live Research Verification & Risk Analytics Console (/verify)       │
└───────────────────▲────────────────────────────────┬───────────────────┘
                    │                                │
            GET /api/ml-health                POST /api/verify
          (Heartbeat Diagnostic)          (Raw Trajectory Payload)
                    │                                │
┌───────────────────┴────────────────────────────────▼───────────────────┐
│                     BACKEND & ORCHESTRATION LAYER                      │
│  • Next.js API Route Handlers (/api/signatures, /api/verify)           │
│  • MongoDB Atlas: Trajectory schema & user enrollment persistence      │
│  • REST proxy with strict TypeScript domain validation                 │
└───────────────────▲────────────────────────────────┬───────────────────┘
                    │                                │
             REST Proxy (JSON)                 REST Proxy (JSON)
                    │                                │
┌───────────────────┴────────────────────────────────▼───────────────────┐
│                    ML INFERENCE ENGINE (Python & FastAPI)              │
│  • FastAPI Microservice (ml/service.py) on port 8000                   │
│  • PyTorch Siamese DWSCNN Neural Model (64-D Hypersphere Space)        │
│  • Sakoe-Chiba DTW Alignment & Kinematic Processor                     │
│  • Pre-cached SVC-2004 Benchmark Galleries (40 Users)                  │
│  • Real-Time Latency: <150 ms                                          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## CHAPTER 9: 5-MEMBER TEAM WORK DIVISION

To ensure a balanced, prestigious distribution where **every member has an indispensable, academically rigorous role** while assigning the **Core AI/Deep Learning** lead to you:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                 5-MEMBER TEAM DIVISION                                 │
├───────────────────┬──────────────────────────────────────────┬─────────────────────────┤
│ Member            │ Role Title                               │ Core Responsibility     │
├───────────────────┼──────────────────────────────────────────┼─────────────────────────┤
│ Member 1 (YOU)    │ Core AI & Deep Metric Learning Architect │ Siamese DWSCNN, Loss,   │
│                   │                                          │ Metric Hypersphere      │
├───────────────────┼──────────────────────────────────────────┼─────────────────────────┤
│ Member 2          │ Kinematic Signal Processing & DTW Lead   │ 10-Channel Trajectory,  │
│                   │                                          │ Sakoe-Chiba Alignment   │
├───────────────────┼──────────────────────────────────────────┼─────────────────────────┤
│ Member 3          │ Biometric Protocol & Statistical Lead    │ Gallery Normalization,  │
│                   │                                          │ Threshold Calibration   │
├───────────────────┼──────────────────────────────────────────┼─────────────────────────┤
│ Member 4          │ Human-Computer Interaction & Frontend    │ Next.js 14, PointerPad, │
│                   │                                          │ Live Kinematic HUD      │
├───────────────────┼──────────────────────────────────────────┼─────────────────────────┤
│ Member 5          │ Distributed Backend & Systems Engineer   │ FastAPI Microservice,   │
│                   │                                          │ MongoDB Persistence     │
└───────────────────┴──────────────────────────────────────────┴─────────────────────────┘
```

### Detailed Member Responsibilities:

#### Member 1: Vishwanath Reddy Janga (YOU) — Core AI & Deep Metric Learning Architect
* **Primary Scope:** Machine Learning / Neural Architecture Design & Training.
* **Key Deliverables:**
  * Implemented the Siamese 1D Depthwise Separable CNN (`SignatureEncoder`, `SiameseNetwork` in `ml/src/siamese_model.py`).
  * Implemented Contrastive Loss with hard margin $m=1.35$ and $L_2$ hyperspherical embedding normalization onto $S^{63}$.
  * Managed the PyTorch training loop (`ml/src/train_siamese.py`) with dynamic epoch subsampling (2,560 pairs/epoch), Cosine Annealing learning rate schedule, and Early Stopping (`patience=3`).
  * Solved the initial overfitting crisis, driving model generalization on unseen signers.
* **Defense Question to Answer:** *"Why did standard LSTMs/BiGRUs fail, and how do Depthwise Separable Convolutions prevent overfitting on small signer cohorts?"*

#### Member 2: Kinematic Signal Processing & DTW Alignment Engineer
* **Primary Scope:** Trajectory Feature Engineering & Time-Series Alignment.
* **Key Deliverables:**
  * Designed the 10-channel kinematic trajectory tensor extraction (`ml/src/features.py`) computing velocity, acceleration, and circular heading direction.
  * Implemented the high-performance Sakoe-Chiba DTW dynamic programming algorithm (`ml/src/dtw.py`) with warping window constraint $W=20$.
  * Formulated the bounded hyperbolic tangent duration penalty ($\tanh$) and acceleration tremor hesitation cost.
* **Defense Question to Answer:** *"How does Sakoe-Chiba DTW handle non-linear signing speed variations while still penalizing skilled forgers?"*

#### Member 3: Biometric Protocol, Gallery Normalization & Statistical Calibration Specialist
* **Primary Scope:** Experimental Protocol, Benchmark Evaluation & Threshold Optimization.
* **Key Deliverables:**
  * Implemented user-disjoint data splitting (`ml/src/dataset_splits.py`) and balanced verification pair generation (`ml/src/pairs.py`).
  * Engineered the User-Adaptive Enrollment Gallery (`UserEnrollmentGallery` in `ml/src/evaluate_siamese.py`) and 1-Nearest Neighbor matching.
  * Formulated the biometric inter-session tolerance factor ($\gamma = 1.25$) and calibrated the optimal decision threshold ($\tau^* = 0.7712$) using balanced biometric accuracy.
  * Generated the official benchmark evaluation reports (Accuracy, EER, FAR, FRR, RIRR, SFRR).
* **Defense Question to Answer:** *"Why does a universal distance threshold fail across different users, and how does user-adaptive ratio normalization solve intra-class variance?"*

#### Member 4: Human-Computer Interaction & Frontend Engineering Lead
* **Primary Scope:** Web Application Shell, Hardware Pointer Capture & Interactive UI.
* **Key Deliverables:**
  * Built the Next.js 14 App Router application shell with TypeScript and Tailwind CSS (`src/app/`).
  * Developed the HTML5 Pointer Events capture pad (`src/components/SignaturePad.tsx`) supporting sub-millisecond hardware capture across active stylus, mouse, and touchscreen.
  * Created the side-by-side visual trajectory replay component (`src/components/SignaturePreviewCanvas.tsx`).
  * Built the interactive research verification console (`src/app/verify/page.tsx`) with real-time kinematic HUD and 4-tier risk assessment display.
* **Defense Question to Answer:** *"How does HTML5 Pointer Events capture raw hardware trajectory data across different devices without rasterizing to an image?"*

#### Member 5: Distributed Backend, Database & ML Systems Engineer
* **Primary Scope:** Microservices Architecture, API Orchestration & Production Deployment.
* **Key Deliverables:**
  * Developed the FastAPI inference microservice (`ml/service.py`) supporting pre-cached benchmark galleries and sub-150ms latency.
  * Engineered Next.js Route Handlers (`src/app/api/verify/route.ts`, `src/app/api/ml-health/route.ts`, `src/app/api/signatures/route.ts`).
  * Designed the MongoDB Atlas document persistence schema for raw trajectory sequences (`src/lib/mongodb.ts`).
  * Configured CORS, environment secrets, and connection diagnostics.
* **Defense Question to Answer:** *"How does the system ensure sub-150ms verification latency while maintaining decoupling between the web frontend and PyTorch ML service?"*

---

## CHAPTER 10: CONCLUSION & RESEARCH UNIQUENESS

1. **Zero Static Rasterization:** Preserves the continuous temporal physics of human motor execution.
2. **Multi-Modal Dual-Engine Fusion:** Combines abstract 64-D deep metric embeddings with sub-millisecond trajectory alignment.
3. **Adaptive Gallery Calibration:** Accommodates individual handwriting variance and multi-session temporal drift.
4. **Empirical Superiority:** Outperforms the IEEE Access 2024 reference baseline ($90.94\%$ vs. $89.20\%$) with a $75\%$ reduction in model parameters.
5. **Production Readiness:** Fully implemented and tested across web and API layers.
