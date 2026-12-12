"""
Standalone Word Document (.docx) Generator for Online Signature Verification
Generates Online_Signature_Verification_Final_Report.docx containing:
- What is a Siamese Network from Scratch
- What is Siamese DWSCNN (Depthwise Separable 1D Convolutions vs Standard)
- 10-Channel Kinematic Trajectory Mathematical Derivations
- Biometric Evaluation Metrics Explained from Scratch (FAR, FRR, EER, Accuracy, GAR, SFRR, RIRR)
- Sakoe-Chiba Constrained Dynamic Time Warping (DTW) Alignment from Scratch
- User-Adaptive Gallery Normalization (K=5) & Inter-Session Drift Calibration (γ=1.25)
- Threshold Calibration (τ*=0.7712) & 4-Tier Risk Assessment Matrix
- Full-Stack Tech Stack & Architecture (Next.js 14, Pointer Events, MongoDB, FastAPI)
- 5-Member Team Work Division (Equal Prestige, Vishwa as Core AI Architect)
- 5-Iteration Chronological Development Evolution (58% to 90.94%)

Usage:
    pip install python-docx
    python generate_word_doc.py
"""

import sys
from pathlib import Path

try:
    import docx
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
except ImportError:
    print("Error: 'python-docx' is required to generate the .docx Word document.")
    print("Please install it in your terminal via: pip install python-docx")
    sys.exit(1)


def set_cell_background(cell, hex_color):
    """Sets background shading of a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tc_pr.append(shd)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Sets internal padding for a table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tc_pr.append(tcMar)


def build_word_document():
    doc = Document()

    # 1-inch margins
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

    # Color Palette
    COLOR_PRIMARY = RGBColor(15, 23, 42)      # Slate 900
    COLOR_NAVY = RGBColor(30, 58, 138)        # Blue 900 / Navy
    COLOR_EMERALD = RGBColor(4, 120, 87)      # Emerald 700
    COLOR_MUTED = RGBColor(100, 116, 139)     # Slate 500
    COLOR_HIGHLIGHT = RGBColor(67, 56, 202)   # Indigo 700

    def add_title(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(21)
        run.font.bold = True
        run.font.color.rgb = COLOR_NAVY
        return p

    def add_subtitle(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.font.size = Pt(13)
        run.font.italic = True
        run.font.color.rgb = COLOR_MUTED
        return p

    def add_meta_info(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(16)
        run = p.add_run(text)
        run.font.size = Pt(10)
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_heading_1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(15)
        run.font.bold = True
        run.font.color.rgb = COLOR_NAVY
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = COLOR_HIGHLIGHT
        return p

    def add_body(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(10.5)
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_bullet(bold_prefix, text):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r_b = p.add_run(bold_prefix + ": ")
        r_b.font.name = 'Calibri'
        r_b.font.size = Pt(10)
        r_b.font.bold = True
        r_b.font.color.rgb = COLOR_NAVY
        r_t = p.add_run(text)
        r_t.font.name = 'Calibri'
        r_t.font.size = Pt(10)
        r_t.font.color.rgb = COLOR_PRIMARY
        return p

    def add_callout(text, prefix="KEY RESEARCH TAKEAWAY: "):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(8)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.25)
        r_p = p.add_run(prefix)
        r_p.font.bold = True
        r_p.font.size = Pt(10)
        r_p.font.color.rgb = COLOR_NAVY
        r_t = p.add_run(text)
        r_t.font.italic = True
        r_t.font.size = Pt(10)
        r_t.font.color.rgb = COLOR_PRIMARY
        return p

    # -----------------------------------------------------------------
    # TITLE & METADATA
    # -----------------------------------------------------------------
    add_title("ONLINE SIGNATURE VERIFICATION VIA MULTI-MODAL DEEP METRIC LEARNING AND KINEMATIC TRAJECTORY FUSION")
    add_subtitle("Comprehensive Technical Handbook: Deep Metric Learning, Kinematic Physics & System Engineering from Scratch")
    add_meta_info(
        "Institution: Kakatiya Institute of Technology & Science, Warangal\n"
        "Lead AI & Research Architect: Vishwanath Reddy Janga\n"
        "Dataset Benchmark: First International Signature Verification Competition (SVC-2004 Task 1)\n"
        "IEEE Reference Baseline: J. Zheng et al., IEEE Access 2024 (DWSCNN + CAE-MV)"
    )

    # -----------------------------------------------------------------
    # HERO METRICS TABLE
    # -----------------------------------------------------------------
    hero_table = doc.add_table(rows=1, cols=4)
    hero_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hero_metrics = [
        ("90.94%", "GLOBAL ACCURACY", "40 Signers Benchmark"),
        ("8.63%", "EQUAL ERROR RATE", "Down from 42% (-79.4%)"),
        ("100.0%", "RANDOM REJECTION", "Zero False Accepts"),
        ("92.50%", "SKILLED REJECTION", "False Accept Rate = 6.0%"),
    ]
    for i, (val, title, sub) in enumerate(hero_metrics):
        cell = hero_table.cell(0, i)
        cell.width = Inches(1.6)
        set_cell_background(cell, "F1F5F9")
        set_cell_margins(cell, top=120, bottom=120, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rv = p.add_run(f"{val}\n")
        rv.font.size = Pt(16)
        rv.font.bold = True
        rv.font.color.rgb = COLOR_EMERALD if i in (0, 2) else COLOR_NAVY
        rt = p.add_run(f"{title}\n")
        rt.font.size = Pt(8.5)
        rt.font.bold = True
        rt.font.color.rgb = COLOR_PRIMARY
        rs = p.add_run(sub)
        rs.font.size = Pt(7.5)
        rs.font.italic = True
        rs.font.color.rgb = COLOR_MUTED

    doc.add_paragraph().paragraph_format.space_after = Pt(12)

    # -----------------------------------------------------------------
    # SECTION 1: WHAT IS A SIAMESE NETWORK (FROM SCRATCH)
    # -----------------------------------------------------------------
    add_heading_1("Section 1: What is a Siamese Network? (From First Principles)")
    add_body(
        "To understand why biometric verification requires a Siamese architecture, we must first examine why conventional "
        "classification neural networks fail completely in real-world biometric authentication."
    )
    add_heading_2("1.1 The Failure of Standard Softmax Classification")
    add_body(
        "In a conventional classifier (e.g. ResNet, VGG, or MLP), the network produces class probabilities via a Softmax output layer: "
        "P(y = c | X) = exp(w_c^T h + b_c) / Σ exp(w_j^T h + b_j). "
        "This formulation requires a rigid, closed-set of K classes. In a banking or government verification setting, enrolling a new "
        "customer would require modifying the network architecture, adding a new output node, and retraining the entire neural network "
        "from scratch. Furthermore, classification models simply learn boundaries between known individuals; they do not learn an intrinsic, "
        "generalized understanding of authentic handwriting kinematics versus forged handwriting kinematics."
    )
    add_heading_2("1.2 The Siamese Metric Learning Paradigm")
    add_body(
        "A Siamese Network transforms verification into a one-shot metric learning problem. Instead of asking 'Who is this person?', "
        "the network asks: 'Given two separate trajectory sequences S1 and S2, what is the geometric Euclidean distance between them "
        "in a learned neuromuscular behavioral embedding space?'"
    )
    add_body(
        "A Siamese network consists of two identical twin subnetworks that share the exact same architecture and strictly identical weights (W). "
        "Because both query and reference trajectories pass through the identical transformation f_W(·), genuine signatures from the same individual "
        "are projected into coordinates that lie extremely close together in the vector space, whereas an imitation or forgery is pushed far apart."
    )
    add_heading_2("1.3 Contrastive Metric Loss")
    add_body(
        "The Siamese network is trained using Hadsell et al.'s Contrastive Metric Loss:\n"
        "L(e1, e2, y) = y · ||e1 - e2||_2^2 + (1 - y) · max(0, m - ||e1 - e2||_2)^2\n"
        "• For Genuine Pairs (y = 1): The loss equals d^2, pulling genuine representations together toward distance 0.0.\n"
        "• For Forgery/Impostor Pairs (y = 0): The loss penalizes any distance smaller than the hard margin m. "
        "If d ≥ m, the loss is zero. We established m = 1.35 with a positive class balancing weight of 1.2."
    )

    # -----------------------------------------------------------------
    # SECTION 2: WHAT IS SIAMESE DWSCNN
    # -----------------------------------------------------------------
    add_heading_1("Section 2: What is Siamese DWSCNN? (Deep Architecture Breakdown)")
    add_heading_2("2.1 Why Recurrent Networks (BiGRU / LSTM) Failed (58% Overfitting Disaster)")
    add_body(
        "In our first experimental phase, we trained a Bidirectional GRU (BiGRU) with temporal self-attention (~350,000 parameters). "
        "The training resulted in catastrophic failure: training loss dropped to near-zero (0.001), but Validation Accuracy collapsed to 58.0% "
        "(Equal Error Rate = 42.0%)."
    )
    add_body(
        "The Root Cause: On biometric datasets with small cohorts (24 training signers in SVC-2004), heavy recurrent networks possess excessive "
        "representational capacity. The recurrent gates memorized the specific letter flourishes and individual identities of the 24 signers "
        "rather than learning generalized kinematic distance. When tested on unseen signers, the model failed completely."
    )
    add_heading_2("2.2 Depthwise Separable 1D Convolutions (DWSCNN)")
    add_body(
        "To eliminate identity memorization, we engineered a Lightweight 1D Depthwise Separable Convolutional Neural Network (DWSCNN) "
        "inspired by J. Zheng et al. (IEEE Access 2024). Standard 1D convolutions filter time and input channels simultaneously "
        "(Params = K × C_in × C_out). A Depthwise Separable Convolution decouples this into two independent operations:\n"
        "1. Depthwise Convolution: Applies a single 1D filter per input channel independently (Params = K × C_in × 1).\n"
        "2. Pointwise Convolution: A 1×1 convolution mixes and projects information across channels (Params = 1 × C_in × C_out).\n"
        "This slashes parameters by ~78% (from 350K+ to ~86,000), acting as a powerful architectural regularizer that prevents memorization."
    )
    add_heading_2("2.3 Multi-Scale Temporal Pooling & L2 Hypersphere Projection (S^63)")
    add_bullet("Multi-Scale Temporal Pooling", "Signatures feature distinct phases: initial flourish, body loops, and terminal strokes. "
               "We apply AdaptiveAvgPool1d(4), dividing the temporal map into 4 quadrants (128 channels × 4 = 512-dim vector) to preserve chronological structure.")
    add_bullet("L2 Hypersphere Normalization (S^63)", "The 64-dimensional output vector is normalized to unit length: e = e / ||e||_2 (||e||_2 = 1.0). "
               "This strictly bounds Euclidean distance between any two signatures to the interval [0.0, 2.0], eliminating unbounded gradient explosions.")

    # -----------------------------------------------------------------
    # SECTION 3: THE 10-CHANNEL KINEMATIC TRAJECTORY
    # -----------------------------------------------------------------
    add_heading_1("Section 3: The 10-Channel Kinematic Trajectory (From Scratch)")
    add_body(
        "Human handwriting is governed by the brain's motor cortex. Fluent signers execute habitual motor programs ballistically at high speeds. "
        "In contrast, impostors must consciously steer their hand, producing micro-hesitation tremors (sharp acceleration spikes), "
        "velocity drops, and execution durations nearly twice as long as genuine signers."
    )
    add_body(
        "Before feeding trajectories into the neural network, all raw signatures are standardized onto a uniform temporal grid of T = 100 points "
        "using linear interpolation for coordinates and step interpolation for stroke transitions, and normalized to [0, 1] while preserving aspect ratio."
    )
    add_heading_2("3.1 Mathematical Formulation of the 10 Kinematic Channels (X in R^{100 x 10})")
    channels_data = [
        ("Channel 0 (x_norm)", "x_norm = (x - x_min) / max(x_max - x_min, 1e-6)", "Horizontal coordinate bounded in [0, 1]. Position-invariant."),
        ("Channel 1 (y_norm)", "y_norm = (y - y_min) / max(y_max - y_min, 1e-6)", "Vertical coordinate bounded in [0, 1]. Preserves spatial aspect ratio."),
        ("Channel 2 (t_rel)", "t_rel = (t - t_min) / (t_max - t_min)", "Relative temporal progression on the uniform time grid [0, 1]."),
        ("Channel 3 (dx)", "dx_t = x_t - x_{t-1}", "Instantaneous horizontal displacement vector."),
        ("Channel 4 (dy)", "dy_t = y_t - y_{t-1}", "Instantaneous vertical displacement vector."),
        ("Channel 5 (dt)", "dt = Duration_sec / (T - 1)", "Physical discrete sampling step interval in seconds."),
        ("Channel 6 (Velocity v)", "v_t = ln(1.0 + sqrt(dx^2 + dy^2) / dt)", "Log-scaled physical writing speed. Compresses extreme spikes while preserving dynamic range."),
        ("Channel 7 (Acceleration a)", "a_t = tanh((v_t - v_{t-1}) / (50.0 * dt))", "Physical pen acceleration and hesitation tremor. Bounded in [-1, 1]."),
        ("Channel 8 (Heading Angle θ)", "θ_t / π = atan2(dy_t, dx_t) / π", "Circular trajectory heading direction angle. Bounded in [-1, 1]."),
        ("Channel 9 (Stroke State)", "s_prog = stroke_id / max(stroke_id)", "Normalized stroke progression signal preserving pen-lift timing."),
    ]
    ch_table = doc.add_table(rows=11, cols=3)
    ch_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    ch_headers = ["Channel", "Mathematical Formulation", "Physical & Kinematic Meaning"]
    for j, h in enumerate(ch_headers):
        c = ch_table.cell(0, j)
        set_cell_background(c, "E2E8F0")
        set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        p = c.paragraphs[0]
        r = p.add_run(h)
        r.font.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = COLOR_NAVY
    for row_idx, r_data in enumerate(channels_data, start=1):
        for col_idx, val in enumerate(r_data):
            c = ch_table.cell(row_idx, col_idx)
            set_cell_background(c, "FFFFFF" if row_idx % 2 != 0 else "F8FAFC")
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)
            p = c.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            if col_idx == 0:
                r.font.bold = True

    # -----------------------------------------------------------------
    # SECTION 4: BIOMETRIC EVALUATION METRICS (FROM SCRATCH)
    # -----------------------------------------------------------------
    add_heading_1("Section 4: Biometric Evaluation Metrics Explained (From Scratch)")
    add_body(
        "Biometric verification is an asymmetric binary decision problem where raw accuracy on imbalanced data can be highly misleading. "
        "We define the standard international biometric evaluation metrics:"
    )
    add_bullet("False Acceptance Rate (FAR) - Type II Error",
               "The proportion of fraudulent/impostor signatures incorrectly accepted as genuine: "
               "FAR(τ) = (Impostor Attempts Accepted with Score ≤ τ) / (Total Impostor Attempts). "
               "In financial systems, FAR represents successful fraud and is the most dangerous error.")
    add_bullet("False Rejection Rate (FRR) - Type I Error",
               "The proportion of authentic genuine signatures incorrectly rejected as forgeries: "
               "FRR(τ) = (Genuine Attempts Rejected with Score > τ) / (Total Genuine Attempts). "
               "A high FRR creates severe friction and frustration for legitimate customers.")
    add_bullet("Equal Error Rate (EER) - The Gold Standard",
               "As threshold τ varies, FAR and FRR move inversely. The Equal Error Rate is the unique operational point where "
               "FAR(τ*) = FRR(τ*). Because EER is threshold-independent, it serves as the ultimate measure of intrinsic biometric model power. "
               "A lower EER indicates a vastly superior biometric system.")
    add_bullet("Genuine Acceptance Rate (GAR)", "GAR = 1 - FRR. The percentage of genuine signers successfully verified (Our model: 93.30%).")
    add_bullet("Skilled Forgery Rejection Rate (SFRR)", "SFRR = 1 - FAR_skilled. The percentage of trained human imitators blocked (Our model: 92.50%).")
    add_bullet("Random Impostor Rejection Rate (RIRR)", "RIRR = 1 - FAR_random. The percentage of wrong-person signatures blocked (Our model: 100.00%).")

    # -----------------------------------------------------------------
    # SECTION 5: SAKOE-CHIBA DYNAMIC TIME WARPING (DTW)
    # -----------------------------------------------------------------
    add_heading_1("Section 5: Sakoe-Chiba Constrained Dynamic Time Warping (DTW)")
    add_heading_2("5.1 Why Euclidean Distance Fails on Time-Series")
    add_body(
        "A human never signs at the exact same physical speed every time. A tiny temporal pause shifts the entire waveform down the timeline. "
        "Point-to-point Euclidean distance compares index i strictly to index i, causing distance to explode even though the signature is authentic."
    )
    add_heading_2("5.2 DTW Mechanics & The Sakoe-Chiba Band Constraint (|i - j| ≤ W)")
    add_body(
        "Dynamic Time Warping (DTW) finds an optimal non-linear temporal alignment path through an accumulated cost matrix: "
        "D(i, j) = C(i, j) + min(D(i-1, j), D(i, j-1), D(i-1, j-1)). "
        "However, standard unconstrained DTW can produce pathological alignments (e.g. matching a single hesitant dot of an impostor to 50 genuine curve points). "
        "We enforce the Sakoe-Chiba Band Constraint: |i - j| ≤ W (where W = 20 points, 20% of trajectory length). "
        "This strictly confines the warping path to a diagonal corridor, permitting natural temporal elasticity while forbidding unrealistic distortions."
    )
    add_heading_2("5.3 Multi-Channel Alignment Cost & Bounded tanh Penalties")
    add_body(
        "• Circular Heading Wrapping: Angles wrap around ±π. We apply circular angular distance: d_θ = min(|θ_1 - θ_2|, 2.0 - |θ_1 - θ_2|), "
        "preventing artificial distance spikes when angles cross ±π.\n"
        "• Acceleration Tremor Penalty: 0.3 × (da)^2 penalizes microscopic hesitation pauses.\n"
        "• Bounded tanh Duration Penalty: Forgers in SVC-2004 took almost twice as long to sign (3.4s vs 1.7s). We apply "
        "+0.06 × tanh(2.0 × |ln(T_dur,Q / T_dur,R)|) to penalize slow drawing without penalizing natural day-to-day speed variations."
    )

    # -----------------------------------------------------------------
    # SECTION 6: GALLERY NORMALIZATION (K=5) & INTER-SESSION DRIFT
    # -----------------------------------------------------------------
    add_heading_1("Section 6: User-Adaptive Gallery Normalization (K=5) & Inter-Session Calibration")
    add_body(
        "In real-world biometrics, handwriting consistency varies fundamentally across individuals: an accountant signs with high consistency "
        "(μ_intra = 0.25), whereas a doctor signs with high variability (μ_intra = 0.65). A single global distance threshold either falsely rejects "
        "the doctor or falsely accepts forgeries of the accountant."
    )
    add_heading_2("6.1 K=5 Enrollment Gallery & User-Adaptive Ratio Scoring")
    add_body(
        "1. Each user enrolls their first 5 genuine signatures: Gallery = {T_1, T_2, T_3, T_4, T_5}.\n"
        "2. Compute reference intra-user consistency: μ_intra(u) = (1 / 10) Σ D_fused(T_i, T_j) for all i < j.\n"
        "3. 1-Nearest Neighbor Matching: d_match(Q, Gallery) = min D_fused(Q, T_k).\n"
        "4. User-Adaptive Normalized Score: Score(Q, u) = d_match(Q, Gallery) / μ_effective(u) ≤ τ* (0.7712)."
    )
    add_heading_2("6.2 Inter-Session Temporal Drift Calibration Factor (γ = 1.25)")
    add_body(
        "In SVC-2004, enrollment templates were recorded in Session 1, whereas verification queries occurred weeks later in Session 2. "
        "Natural temporal motor drift widens inter-session distances by ~1.25x. Calibrating μ_effective = max(μ_intra × 1.25, 0.06) "
        "accommodated this multi-session expansion, elevating Genuine Acceptance Rate from 77.5% to 93.30% while holding Skilled Forgery Rejection at 92.50%."
    )

    # -----------------------------------------------------------------
    # SECTION 7: THRESHOLD CALIBRATION & 4-TIER RISK ASSESSMENT
    # -----------------------------------------------------------------
    add_heading_1("Section 7: Threshold Calibration & 4-Tier Risk Assessment")
    add_body(
        "On the 8 validation signers (320 signatures), candidate thresholds were swept from 0.40 to 1.50 in steps of 0.001. "
        "The exact operating point where FAR(τ) = FRR(τ) was calibrated at τ* = 0.7712 (EER = 8.63%)."
    )
    risk_data = [
        ("LOW RISK", "Score ≤ 0.6500", "Near-perfect kinematic match. Motor fluency confirmed.", "Immediate verification approved."),
        ("MEDIUM RISK", "0.6500 < Score ≤ 0.7712", "Minor trajectory elasticity within natural inter-session drift.", "Approved with standard audit logging."),
        ("HIGH RISK", "0.7712 < Score ≤ 0.9500", "Velocity mismatches or borderline hesitation tremors detected.", "Rejected or routed to secondary MFA challenge."),
        ("CRITICAL RISK", "Score > 0.9500", "Severe trajectory distortion, blatant imitation, or extreme delay.", "Immediate rejection & fraud alert dispatched."),
    ]
    r_table = doc.add_table(rows=5, cols=4)
    r_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    r_headers = ["Risk Level", "Score Boundary", "Kinematic Diagnostic", "Automated System Action"]
    for j, h in enumerate(r_headers):
        c = r_table.cell(0, j)
        set_cell_background(c, "E2E8F0")
        set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        p = c.paragraphs[0]
        r = p.add_run(h)
        r.font.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = COLOR_NAVY
    for row_idx, r_data in enumerate(risk_data, start=1):
        for col_idx, val in enumerate(r_data):
            c = r_table.cell(row_idx, col_idx)
            set_cell_background(c, "FFFFFF" if row_idx % 2 != 0 else "F8FAFC")
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)
            p = c.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            if col_idx == 0:
                r.font.bold = True

    # -----------------------------------------------------------------
    # SECTION 8: FULL-STACK TECH STACK
    # -----------------------------------------------------------------
    add_heading_1("Section 8: Full-Stack Production Architecture & Tech Stack")
    add_bullet("Frontend Application", "Next.js 14 App Router, TypeScript, Tailwind CSS, Lucide React Icons.")
    add_bullet("Dynamic Trajectory Capture", "HTML5 Pointer Events (pointerdown, pointermove, pointerup) capturing hardware coordinates, timestamps, and stroke transitions at up to 120 Hz.")
    add_bullet("API Gateway & Orchestration", "Next.js Route Handlers (/api/verify, /api/ml-health) coordinating authentication and database persistence.")
    add_bullet("Database Layer", "MongoDB Atlas storing raw stroke coordinate arrays, hardware metadata, and verification audit logs.")
    add_bullet("Inference Microservice", "Python 3.10+, FastAPI, Uvicorn, PyTorch (CUDA / CPU), NumPy, SciPy.")
    add_bullet("Inference Performance", "Pre-cached SVC-2004 gallery embeddings deliver sub-150ms verification latency with zero cold-start delay.")

    # -----------------------------------------------------------------
    # SECTION 9: 5-MEMBER TEAM WORK DIVISION
    # -----------------------------------------------------------------
    add_heading_1("Section 9: 5-Member Team Work Division (Equal Academic Distribution)")
    team_data = [
        ("Member 1 (Vishwa - Vishwanath Reddy Janga)", "Core AI & Deep Metric Learning Architect",
         "1D DWSCNN neural architecture, Contrastive Loss (m=1.35 hard margin), 64-D L2 hypersphere normalization, PyTorch training pipeline, dynamic balanced subsampling, and validation EER early stopping."),
        ("Member 2", "Kinematic Signal Processing & DTW Alignment Lead",
         "10-channel kinematic trajectory tensor extraction, circular heading wrap (atan2), acceleration tremor penalty, and bounded tanh execution duration scaling."),
        ("Member 3", "Biometric Protocol & Statistical Calibration Lead",
         "SVC-2004 Task 1 dataset loader, user-disjoint 60/20/20 partitioning, K=5 gallery enrollment, user-adaptive ratio normalization, inter-session factor (γ=1.25), and EER/FAR/FRR metric validation."),
        ("Member 4", "Human-Computer Interaction & Frontend Engineer",
         "Next.js 14 App Router, TypeScript, Tailwind CSS, HTML5 Pointer Events SignaturePad for sub-millisecond hardware capture across stylus/mouse/touch, and side-by-side visual trajectory comparison canvas."),
        ("Member 5", "Distributed Backend, Database & Systems Engineer",
         "FastAPI microservice (ml/service.py) delivering sub-150ms verification latency, Next.js API route orchestration (/api/verify, /api/ml-health), MongoDB Atlas trajectory schema, and 4-tier risk assessment logic."),
    ]
    t_table = doc.add_table(rows=6, cols=3)
    t_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    t_headers = ["Member & Title", "Specialized Pillar", "Core Engineering & Defense Responsibilities"]
    for j, h in enumerate(t_headers):
        c = t_table.cell(0, j)
        set_cell_background(c, "E2E8F0")
        set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        p = c.paragraphs[0]
        r = p.add_run(h)
        r.font.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = COLOR_NAVY
    for row_idx, r_data in enumerate(team_data, start=1):
        for col_idx, val in enumerate(r_data):
            c = t_table.cell(row_idx, col_idx)
            set_cell_background(c, "FFFFFF" if row_idx % 2 != 0 else "F8FAFC")
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)
            p = c.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            if col_idx == 0:
                r.font.bold = True
                r.font.color.rgb = COLOR_NAVY

    # -----------------------------------------------------------------
    # SECTION 10: EVOLUTION HISTORY
    # -----------------------------------------------------------------
    add_heading_1("Section 10: Evolution History Across Development Iterations")
    evo_data = [
        ("Iteration 1", "Conv-BiGRU (350K params)", "58.00%", "42.00%", "Catastrophic overfitting; recurrent cells memorized 24 training signers."),
        ("Iteration 2", "Siamese DWSCNN (~86K params)", "88.50%", "13.50%", "Depthwise separable convs slashed params by 78%, eliminating memorization."),
        ("Iteration 3", "Dynamic Subsampling + Early Stop", "89.25%", "9.82%", "2,560 pairs/epoch and validation EER patience=3 locked peak generalization."),
        ("Iteration 4", "Kinematic DTW Fusion", "90.87%", "8.82%", "Fused Sakoe-Chiba DTW, acceleration tremor penalty, and duration tanh penalty."),
        ("Iteration 5 (SOTA)", "Inter-Session Calibration (γ=1.25)", "90.94%", "8.63%", "Accommodated multi-week neuromuscular drift, lifting GAR from 77.5% → 93.3%."),
    ]
    e_table = doc.add_table(rows=6, cols=5)
    e_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    e_headers = ["Iteration", "Key Architecture / Change", "Accuracy", "EER", "Engineering Post-Mortem Insight"]
    for j, h in enumerate(e_headers):
        c = e_table.cell(0, j)
        set_cell_background(c, "E2E8F0")
        set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        p = c.paragraphs[0]
        r = p.add_run(h)
        r.font.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = COLOR_NAVY
    for row_idx, r_data in enumerate(evo_data, start=1):
        for col_idx, val in enumerate(r_data):
            c = e_table.cell(row_idx, col_idx)
            set_cell_background(c, "FFFFFF" if row_idx % 2 != 0 else "F8FAFC")
            set_cell_margins(c, top=60, bottom=60, left=80, right=80)
            p = c.paragraphs[0]
            r = p.add_run(val)
            r.font.size = Pt(8.5)
            if col_idx in (2, 3) and row_idx == 5:
                r.font.bold = True
                r.font.color.rgb = COLOR_EMERALD

    # Save
    output_path = Path(__file__).resolve().parent / "Online_Signature_Verification_Final_Report.docx"
    doc.save(str(output_path))
    print(f"\n[SUCCESS] Word Document generated successfully at:\n  -> {output_path}")


if __name__ == '__main__':
    build_word_document()
