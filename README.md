# Online Signature Verification System

A research-oriented web platform investigating robust online/dynamic signature verification using dynamic temporal trajectory features and deep metric learning.

---

## 1. Project Title & Overview

**Title:** ONLINE SIGNATURE VERIFICATION  
**Scope:** Strictly Dynamic / Online Signature Verification  

Unlike static image-based signature verification, this system captures dynamic time-dependent point trajectories \((x, y, t, \text{strokeId})\) recorded during the signing process across mouse, touchscreen, and active stylus hardware devices. The research objective is to investigate behavioral dynamics (stroke sequence, temporal durations, derived velocities, accelerations, and directions) to perform secure user verification.

---

## 2. Current Development Phase

**Current Phase:** `Phase 0 — Project Foundation`

### Phase Status Overview:
- [x] **Phase 0 — Project Foundation:** Establish Next.js App Router, TypeScript domain types, clean application shell, and project decision records.
- [ ] **Phase 1 — Trajectory Data Schema & Signature Pad:** HTML5 Pointer Events dynamic signature capture pad. *(Planned)*
- [ ] **Phase 2 — Persistence Layer (MongoDB):** Storage schema for raw trajectory records and user identity. *(Planned)*
- [ ] **Phase 3 — Temporal Feature Preprocessing:** Feature extraction pipeline (velocity, acceleration, spatial normalization). *(Planned)*
- [ ] **Phase 4 — Baseline Model (DWSCNN / Zheng et al., IEEE Access 2024):** IEEE reference baseline implementation. *(Planned)*
- [ ] **Phase 5 — Proposed Model & Siamese Metric Learning:** Deep metric learning architecture & FastAPI service integration. *(Planned)*
- [ ] **Phase 6 — Evaluation & Comparative Analysis:** Empirical benchmark metrics (FAR, FRR, EER, ROC analysis). *(Planned)*

---

## 3. Technology Stack

### Application & Web Layer
- **Framework:** Next.js (App Router, Node.js 18+)
- **Language:** TypeScript (Strict mode enabled)
- **Styling:** Tailwind CSS (Minimal, professional research prototype design system)
- **Icons:** Lucide React

### Backend & Storage *(Planned for Phase 2)*
- **Database:** MongoDB (Raw trajectory persistence)

### Machine Learning & Service Layer *(Planned for Phase 4/5)*
- **Environment:** Python 3.10+
- **Deep Learning Framework:** PyTorch
- **API Boundary:** FastAPI

---

## 4. System Architecture

The application is structured around a clear separation between the web/application frontend and the Python ML service boundary:

```
+-------------------------------------------------------------+
|                      NEXT.JS APP ROUTER                     |
|  - Pointer Events Canvas Capture (Phase 1)                  |
|  - Application Shell & Route Handlers                       |
|  - TypeScript Domain Types (types/signature.ts)             |
+------------------------------+------------------------------+
                               |
                               v
+------------------------------+------------------------------+
|                     DATABASE PERSISTENCE                    |
|  - MongoDB Raw Signature Collection (Phase 2)               |
+------------------------------+------------------------------+
                               |
                               v (FastAPI REST Endpoint)
+------------------------------+------------------------------+
|                    PYTHON ML SERVICE LAYER                  |
|  - Trajectory Preprocessing & Behavioral Features (Phase 3) |
|  - DWSCNN Baseline Model (Zheng et al., 2024) (Phase 4)     |
|  - Siamese Deep Metric Learning Network (Phase 5)           |
+-------------------------------------------------------------+
```

---

## 5. Directory Structure

```
Online_signature_verification/
├── ANTIGRAVITY_MASTER_RULES.md # Project master rules & constraints
├── PROJECT_DECISIONS.md        # Architectural decision log (D001-D010)
├── DEVELOPMENT_LOG.md          # Phased execution log
├── README.md                   # System documentation
├── .env.example                # Environment variable template
├── next.config.js              # Next.js configuration
├── tsconfig.json               # TypeScript compiler setup
├── tailwind.config.js          # Tailwind CSS theme configuration
├── postcss.config.js           # PostCSS configuration
├── package.json                # Project dependencies & scripts
└── src/
    ├── app/                    # Next.js App Router pages & layout
    │   ├── layout.tsx          # Root layout & application shell
    │   ├── page.tsx            # Overview & research objective landing page
    │   ├── login/              # Placeholder: User authentication
    │   ├── dashboard/          # Placeholder: User dashboard
    │   ├── enroll/             # Placeholder: Signature enrollment
    │   ├── verify/             # Placeholder: Signature verification
    │   ├── history/            # Placeholder: Verification history
    │   └── admin/              # Placeholder: Research analytics
    ├── components/             # Reusable UI components
    │   ├── Header.tsx          # Main header & phase indicator
    │   ├── Navigation.tsx      # Navigation bar with route status
    │   └── PageContainer.tsx   # Page wrapper with placeholder notices
    ├── lib/                    # Shared constants & utilities
    │   └── constants.ts        # App metadata & route configuration
    └── types/                  # Centralized TypeScript domain types
        └── signature.ts        # Raw trajectory domain data contract
```

---

## 6. Installation & Local Development

### Prerequisites
- Node.js 18.0.0 or higher
- npm 9.0.0 or higher

### Step 1: Install Dependencies
```bash
npm install
```

### Step 2: Run Development Server
```bash
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser to view the application shell.

### Step 3: Type Check & Production Build
```bash
# Run strict TypeScript compiler check
npm run type-check

# Run production build validation
npm run build
```

---

## 7. Current Limitations & Research Integrity Note

- **No Active Capture Canvas:** Pointer events trajectory capture will be built in Phase 1.
- **No Active Backend / Database:** MongoDB connection is deferred to Phase 2.
- **No Fake Metrics:** In compliance with strict research ethics, no simulated accuracy, FAR, FRR, EER, or similarity confidence scores are rendered in Phase 0. Real metrics will only be reported following experimental evaluation in Phase 6.
