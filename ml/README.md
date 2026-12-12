# Online Signature Verification — Python ML Preprocessing & Dataset Pipeline

This directory contains the separate Python machine learning preprocessing and dataset pipeline for the **Online Signature Verification** research project.

---

## 1. Research Scope & Pipeline Architecture

The pipeline processes raw dynamic time-series signatures \((x, y, t, \text{strokeId}, \text{pressure?})\) captured from mouse, touchscreen, and active stylus devices into ML-ready temporal feature sequence matrices of shape \((T \times F)\).

```
[MongoDB Atlas "signatures" Collection] / [data/raw/*.json]
                         │
                         ▼
             [ml/src/data_loader.py]
                         │
                         ▼
            [Step A: Signature Validation]
                         │
                         ▼
        [Step B: Bounding-Box Normalization]
                         │
                         ▼
      [Step C: Monotonic Temporal Resampling (T=100)]
                         │
                         ▼
       [Step D: Behavioral Feature Channels (F=10/11)]
                         │
                         ▼
   [PyTorch Dataset & User-Level Split (ml/src/dataset.py)]
```

---

## 2. Directory Structure

```
ml/
├── README.md                 # ML pipeline documentation
├── requirements.txt          # Python dependencies
├── .env.example              # Environment variables template
├── config.py                 # Centralized parameters & path setup
├── data/
│   ├── raw/                  # Offline JSON signature raw samples
│   └── processed/            # Serialized feature tensors & debug plots
├── src/
│   ├── __init__.py           # Package exports
│   ├── data_loader.py        # pymongo & local JSON raw data reader
│   ├── preprocessing.py     # Validation, bounding-box norm, resampling
│   ├── features.py           # Derived dynamic features (v, a, theta, etc.)
│   ├── dataset.py            # PyTorch Dataset & user leakage-free splits
│   ├── inspect_dataset.py    # Dataset CLI inspection tool
│   └── visualize.py          # Trajectory & temporal profile visualizer
└── tests/
    └── test_preprocessing.py # Pytest unit test suite
```

---

## 3. Behavioral Feature Channel Definitions

Each signature trajectory is converted into a 2D matrix of shape \((T \times F)\) where \(T=100\) (configurable sequence length) and \(F=10\) (or \(F=11\) if hardware pressure is present):

| Index | Feature Channel | Description | Formula / Range |
|-------|-----------------|-------------|-----------------|
| 0 | `x_norm` | Bounding-box normalized X coordinate | \([0.0, 1.0]\) |
| 1 | `y_norm` | Bounding-box normalized Y coordinate | \([0.0, 1.0]\) |
| 2 | `t_rel` | Relative elapsed signing time | \(t - t_0\) (ms) |
| 3 | `dx` | Spatial X movement delta | \(x_i - x_{i-1}\) |
| 4 | `dy` | Spatial Y movement delta | \(y_i - y_{i-1}\) |
| 5 | `dt` | Temporal delta | \(\max(t_i - t_{i-1}, \epsilon)\) |
| 6 | `velocity` | Derived trajectory velocity | \(\frac{\sqrt{dx^2 + dy^2}}{dt}\) |
| 7 | `acceleration` | Derived trajectory acceleration | \(\frac{\Delta v}{dt}\) |
| 8 | `direction` | Heading angle in radians | \(\operatorname{atan2}(dy, dx) \in [-\pi, \pi]\) |
| 9 | `stroke_state` | Discrete stroke sequence indicator | \(0, 1, 2, \dots\) |
| 10 | `pressure` *(Optional)* | Hardware stylus pen pressure | \([0.0, 1.0]\) (Omits if mouse/touch) |

---

## 4. Quick Start & Execution

### Step 1: Install Dependencies
```bash
pip install -r ml/requirements.txt
```

### Step 2: Run Unit Tests
```bash
pytest ml/tests
```

### Step 3: Run Dataset Inspection Tool
```bash
# Query MongoDB Atlas directly
python ml/src/inspect_dataset.py

# Or inspect local offline JSON samples
python ml/src/inspect_dataset.py --local
```

### Step 4: Run Trajectory Visualizer
```bash
python ml/src/visualize.py
```

---

## 5. Data Leakage Prevention

To evaluate model generalization accurately, the dataset utility [`create_user_splits`](file:///e:/Online_signature_verification/ml/src/dataset.py) splits **users** rather than random signatures. Signatures from the same individual will never appear in both training and test sets.
