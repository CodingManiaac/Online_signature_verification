import argparse
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any

try:
    from config import PROCESSED_DATA_DIR
except ImportError:
    from ..config import PROCESSED_DATA_DIR

try:
    from .data_loader import SignatureDataLoader
    from .features import process_raw_signature_to_sequence
except ImportError:
    from data_loader import SignatureDataLoader
    from features import process_raw_signature_to_sequence

def visualize_signature(raw_record: Dict[str, Any], output_filename: str = "signature_visualization.png"):
    """
    Research debugging tool to visualize raw vs. normalized trajectory
    and derived behavioral velocity/acceleration profiles over time.
    """
    feature_matrix, feature_names, meta = process_raw_signature_to_sequence(raw_record, target_len=100)

    # Extract channels from matrix
    x_norm = feature_matrix[:, 0]
    y_norm = feature_matrix[:, 1]
    t_rel = feature_matrix[:, 2]
    velocity = feature_matrix[:, 6]
    acceleration = feature_matrix[:, 7]
    direction = feature_matrix[:, 8]
    stroke_state = feature_matrix[:, 9]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Raw Trajectory Plot
    ax1 = axes[0]
    ax1.set_title(f"Raw Trajectory ({meta['deviceType'].capitalize()})")
    for stroke in raw_record['strokes']:
        pts = stroke['points']
        sx = [p['x'] for p in pts]
        sy = [p['y'] for p in pts]
        ax1.plot(sx, sy, marker='o', markersize=2, label=f"Stroke {stroke['strokeId']}")
    ax1.invert_yaxis()  # Canvas coordinates have Y pointing downwards
    ax1.set_xlabel("X (px)")
    ax1.set_ylabel("Y (px)")
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 2. Bounding-Box Normalized Trajectory Plot
    ax2 = axes[1]
    ax2.set_title("Normalized Trajectory (Resampled T=100)")
    ax2.plot(x_norm, y_norm, color='navy', linewidth=1.5, marker='.', markersize=3)
    ax2.invert_yaxis()
    ax2.set_xlabel("X Normalized [0, 1]")
    ax2.set_ylabel("Y Normalized [0, 1]")
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(1.05, -0.05)
    ax2.grid(True, linestyle='--', alpha=0.5)

    # 3. Dynamic Behavioral Feature Profiles over Time
    ax3 = axes[2]
    ax3.set_title("Derived Dynamic Temporal Profiles")
    ax3.plot(t_rel, velocity, label="Velocity v(t)", color='crimson', linewidth=1.2)
    ax3.plot(t_rel, acceleration, label="Acceleration a(t)", color='teal', linewidth=1.2, linestyle=':')
    ax3.set_xlabel("Relative Time (ms)")
    ax3.set_ylabel("Kinematic Magnitude")
    ax3.legend(loc='upper right', fontsize=8)
    ax3.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = PROCESSED_DATA_DIR / output_filename
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Visualization saved successfully to: {out_path}")

if __name__ == '__main__':
    loader = SignatureDataLoader()
    try:
        records = loader.load_from_mongodb()
    except Exception:
        records = loader.load_from_local_json()

    if records:
        visualize_signature(records[0])
    else:
        print("No signature records found to visualize.")
