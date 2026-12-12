# ONLINE SIGNATURE VERIFICATION - PROJECT RULES

Refer to [ANTIGRAVITY_MASTER_RULES.md](file:///e:/Online_signature_verification/ANTIGRAVITY_MASTER_RULES.md) for full project specifications and guidelines.

Key Constraints & Guidelines:
1. STRICTLY Online/Dynamic Signature Verification (trajectory-based: x, y, timestamp, stroke state, velocity, acceleration, direction).
2. NO static image verification, NO OCR, NO image rasterization as primary model input.
3. NEVER fake/invent research metrics (accuracy, FAR, FRR, EER, similarity scores, etc.).
4. Reference Baseline: J. Zheng et al. (DWSCNN + CAE-MV, IEEE Access 2024). Keep baseline separate from proposed model.
5. Tech Stack: Next.js (TypeScript, App Router, Tailwind), MongoDB, Python (PyTorch), FastAPI.
6. Professional research UI: Clean, minimal, modern, readable.
7. Anti-Rework & Stop Rules: Validate interfaces before implementation, follow strict phase-based completion and verification.
