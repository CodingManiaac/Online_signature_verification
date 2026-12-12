# ONLINE SIGNATURE VERIFICATION - MASTER RULES & RESEARCH SPECIFICATION

You are working on a research-oriented final-year project titled:

ONLINE SIGNATURE VERIFICATION

The project is STRICTLY ONLINE/DYNAMIC SIGNATURE VERIFICATION.

The system captures a user's signature as a time-dependent trajectory rather than as a static image.

The primary research objective is to investigate robust online signature verification using behavioral and temporal information.

==================================================
CORE TECHNOLOGY STACK
==================================================

Frontend:
- Next.js
- TypeScript
- App Router
- Tailwind CSS

Backend/application:
- Next.js Route Handlers / API layer where appropriate

Database:
- MongoDB

Machine Learning:
- Python
- PyTorch

ML service:
- FastAPI

The frontend/application and ML system must remain modular.

==================================================
CORE DATA CONCEPT
==================================================

A signature is NOT primarily treated as an image.

The primary representation is trajectory data containing information such as:

- X coordinate
- Y coordinate
- timestamp
- stroke identifier/state
- derived velocity
- derived acceleration
- direction
- other experimentally justified temporal/behavioral features

Pressure may be included only when the input device actually provides pressure data.

Never fabricate pressure values.

Mouse, touch and stylus devices may provide different raw information.

The system should convert available information into a common representation wherever technically appropriate.

==================================================
RESEARCH ARCHITECTURE
==================================================

The intended conceptual pipeline is:

Digital Signature Capture
        ↓
Raw Trajectory
        ↓
Preprocessing
        ↓
Behavioral / Temporal Features
        ↓
Temporal Representation
        ↓
Metric Learning / Siamese Architecture
        ↓
Embedding
        ↓
Similarity / Distance
        ↓
Threshold Calibration
        ↓
Genuine / Forged

The exact final neural architecture is NOT fixed until experimentation is completed.

Do not claim that a model is superior before experiments demonstrate it.

==================================================
IMPORTANT RESEARCH RULE
==================================================

Do not invent research results.

Never hard-code fake:
- accuracy
- FAR
- FRR
- EER
- TAR
- similarity scores
- model performance
- dataset results

If a value has not been experimentally obtained, represent it as unavailable/not measured.

==================================================
IEEE BASELINE
==================================================

The project uses the paper:

J. Zheng et al.,
“DWSCNN Online Signature Verification Algorithm Based on CAE-MV Feature Dimensionality Reduction,”
IEEE Access, 2024.

This paper is a reference/baseline.

Its architecture must NOT automatically be presented as our final proposed model.

Where required, maintain a separate baseline implementation so that our proposed approach can later be compared experimentally.

==================================================
ONLINE SCOPE
==================================================

Current scope is ONLY online signature verification.

Do NOT implement static/offline image signature verification.

Do NOT build OCR-based signature verification.

Do NOT convert the signature into an image and treat that image as the primary verification input.

Offline/static verification may be mentioned only as future scope.

==================================================
ENGINEERING RULES
==================================================

Before changing existing code:

1. Inspect the existing project structure.
2. Inspect relevant files.
3. Reuse existing components where possible.
4. Do not rewrite working code unnecessarily.
5. Do not introduce duplicate implementations.
6. Do not create unnecessary dependencies.
7. Do not change database schemas without considering backward compatibility.
8. Do not change API contracts casually.
9. Keep research/ML code separate from UI code.
10. Keep reusable types centralized.
11. Use TypeScript types rather than repeated inline object definitions.
12. Validate external/user input.
13. Handle errors explicitly.
14. Never use fake backend responses to make a feature appear complete.
15. If a real integration is not implemented yet, clearly mark it as pending rather than simulating it.

==================================================
UI RULES
==================================================

The application should look like a professional research prototype.

Prefer:
- clean
- minimal
- modern
- readable
- accessible
- responsive

Avoid:
- excessive gradients
- excessive animations
- flashy dashboards
- unnecessary 3D effects
- meaningless decorative components

The UI should communicate the purpose of the system clearly.

==================================================
STOP RULE
==================================================

At the end of each phase:

1. Verify the implementation.
2. Fix errors caused by that phase.
3. Run appropriate tests/build/type checks.
4. Report exactly what was completed.
5. Report files created/modified.
6. Report any known limitations.
7. Do NOT start the next phase.
8. Do NOT implement features belonging to future phases unless explicitly requested.

STOP after the current phase is complete.

==================================================
ANTI-REWORK RULE
==================================================

Before implementing a feature, determine:

- what data it produces
- what consumes that data later
- what interface/schema is needed
- whether the design can remain compatible with future ML integration

Do not build temporary structures when a stable interface can be defined now.
