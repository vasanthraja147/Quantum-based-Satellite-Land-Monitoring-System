# ==============================================================================
# inference.py  —  Real-Time Prediction Engine
# Loads saved SVM + PCA + Quantum models and predicts land-use class.
#
# Used by app.py as:
#   from inference import load_models, predict
#   models = load_models()
#   result = predict(image_path, models)
#
# Result dict keys (must match app.py /predict response):
#   { svm_label, svm_confidence, qvc_label, qvc_confidence, class_names }
# ==============================================================================

import os
import numpy as np
import torch
import joblib

from model import HybridQuantumClassifier
from utils import preprocess_image

# ==============================================================================
# Default config  (overridden at runtime from saved metadata if available)
# ==============================================================================

SAVE_DIR  = "saved_models"
N_QUBITS  = 4
N_LAYERS  = 2

# ==============================================================================
# Helper: Load model metadata (saved alongside weights)
# ==============================================================================

def _load_meta(save_dir: str) -> dict:
    """
    Try to load training metadata (class names, mode, n_qubits, n_layers)
    saved by app.py alongside the model weights.
    Falls back to defaults if file not found.
    """
    meta_path = os.path.join(save_dir, "model_meta.json")
    if os.path.exists(meta_path):
        import json
        with open(meta_path) as f:
            return json.load(f)
    # Fallback defaults — matches train.py default classes
    return {
        "class_names": ["Forest", "Highway"],
        "binary_mode": True,
        "n_qubits":    N_QUBITS,
        "n_layers":    N_LAYERS,
    }


# ==============================================================================
# load_models()
# ==============================================================================

def load_models(save_dir: str = SAVE_DIR) -> dict:
    """
    Load SVM, PCA, and Quantum model(s) from disk.

    Args:
        save_dir: Directory where saved_models/*.pkl / *.pth files live.

    Returns:
        dict with keys: "svm", "pca", "qvc", "class_names", "binary_mode",
                        "n_qubits", "n_layers"

    Raises:
        FileNotFoundError if required model files are missing.
    """
    print("=" * 60)
    print("  LOADING MODELS")
    print("=" * 60)

    # ── SVM & PCA ─────────────────────────────────────────────────────────────
    svm_path = os.path.join(save_dir, "svm_model.pkl")
    pca_path = os.path.join(save_dir, "pca_model.pkl")

    for path in (svm_path, pca_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model file not found: {path}\n"
                f"Run training first to generate saved models in '{save_dir}/'."
            )

    svm_model = joblib.load(svm_path)
    pca_model = joblib.load(pca_path)
    print(f"  ✓ SVM model loaded     ({svm_path})")
    print(f"  ✓ PCA model loaded     ({pca_path})")

    # ── Metadata ──────────────────────────────────────────────────────────────
    meta        = _load_meta(save_dir)
    class_names = meta["class_names"]
    binary_mode = meta["binary_mode"]
    n_qubits    = meta.get("n_qubits", N_QUBITS)
    n_layers    = meta.get("n_layers", N_LAYERS)

    print(f"  ✓ Classes: {class_names}")
    print(f"  ✓ Mode   : {'Binary' if binary_mode else 'One-vs-Rest (multi)'}")
    print(f"  ✓ Qubits : {n_qubits}  |  Layers: {n_layers}")

    # ── Quantum model(s) ──────────────────────────────────────────────────────
    if binary_mode:
        qvc_path = os.path.join(save_dir, "qvc_model.pth")
        if not os.path.exists(qvc_path):
            raise FileNotFoundError(f"Quantum model not found: {qvc_path}")
        qvc = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
        qvc.load_state_dict(torch.load(qvc_path, map_location="cpu", weights_only=True))
        qvc.eval()
        print(f"  ✓ Quantum model loaded (binary)  ({qvc_path})")
    else:
        # One-vs-Rest: one model per class
        qvc = []
        for i in range(len(class_names)):
            path = os.path.join(save_dir, f"qvc_model_class_{i}.pth")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Quantum model not found: {path}")
            m = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
            m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            m.eval()
            qvc.append(m)
        print(f"  ✓ {len(qvc)} Quantum models loaded (One-vs-Rest)")

    print("  ✅ All models ready.\n")

    return {
        "svm":         svm_model,
        "pca":         pca_model,
        "qvc":         qvc,
        "class_names": class_names,
        "binary_mode": binary_mode,
        "n_qubits":    n_qubits,
        "n_layers":    n_layers,
    }


# ==============================================================================
# predict()
# ==============================================================================

def predict(image_path: str, models: dict) -> dict:
    """
    Run SVM + Quantum prediction on a single satellite image.

    Args:
        image_path: Path to the input image file (jpg/png/tif).
        models:     Dict returned by load_models().

    Returns:
        dict with keys:
            svm_label      (str)   — predicted class name
            svm_confidence (float) — 0–100 percentage
            qvc_label      (str)   — predicted class name
            qvc_confidence (float) — 0–100 percentage
            class_names    (list)  — all class names the models know
    """
    svm_model   = models["svm"]
    pca_model   = models["pca"]
    qvc_model   = models["qvc"]
    class_names = models["class_names"]
    binary_mode = models["binary_mode"]

    # ── Step 1: Preprocess image ──────────────────────────────────────────────
    # preprocess_image() returns a flat (1024,) numpy array (32x32 grayscale)
    raw_feat = preprocess_image(image_path).reshape(1, -1)   # shape (1, 1024)

    # ── Step 2: PCA projection ────────────────────────────────────────────────
    pca_feat = pca_model.transform(raw_feat)                 # shape (1, n_qubits)

    # ── Step 3: SVM prediction ────────────────────────────────────────────────
    svm_idx   = int(svm_model.predict(pca_feat)[0])
    svm_proba = svm_model.predict_proba(pca_feat)[0]         # shape (n_classes,)

    # Guard against index out of range (mismatch between class_names and SVM classes)
    svm_idx   = min(svm_idx, len(class_names) - 1)
    svm_label = class_names[svm_idx]
    svm_conf  = float(svm_proba[svm_idx]) * 100

    # ── Step 4: Quantum prediction ────────────────────────────────────────────
    feat_norm = _normalize_to_pi(pca_feat)                         # scale to [0, π]
    feat_t    = torch.tensor(feat_norm, dtype=torch.float32)       # shape (1, n_qubits)

    with torch.no_grad():
        if binary_mode:
            # Single model → binary output via sigmoid
            raw_score    = float(qvc_model(feat_t).item())
            qvc_idx      = 1 if raw_score >= 0 else 0
            conf_sigmoid = float(torch.sigmoid(torch.tensor(raw_score)).item())
            # For class 0 the confidence is 1 - sigmoid
            qvc_conf     = conf_sigmoid * 100 if qvc_idx == 1 else (1 - conf_sigmoid) * 100
        else:
            # OvR: collect raw scores from each binary model, then softmax
            scores   = np.array([float(m(feat_t).item()) for m in qvc_model])
            exp_s    = np.exp(scores - scores.max())
            softmax  = exp_s / exp_s.sum()
            qvc_idx  = int(np.argmax(softmax))
            qvc_conf = float(softmax[qvc_idx]) * 100

    qvc_idx   = min(qvc_idx, len(class_names) - 1)
    qvc_label = class_names[qvc_idx]

    return {
        "svm_label":      svm_label,
        "svm_confidence": round(svm_conf,  2),
        "qvc_label":      qvc_label,
        "qvc_confidence": round(qvc_conf,  2),
        "class_names":    list(class_names),
    }


# ==============================================================================
# Helper: normalize a 2D array to [0, π]
# ==============================================================================

def _normalize_to_pi(x: np.ndarray) -> np.ndarray:
    """Scale all values in x to the range [0, π] required by AngleEmbedding."""
    x_min, x_max = x.min(), x.max()
    if x_max - x_min < 1e-9:
        return np.zeros_like(x)
    return (x - x_min) / (x_max - x_min) * np.pi


# ==============================================================================
# CLI test helper
# ==============================================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python inference.py <path_to_image.jpg>")
        print("       python inference.py <path_to_image.jpg> <save_dir>")
        sys.exit(1)

    img_path  = sys.argv[1]
    save_dir  = sys.argv[2] if len(sys.argv) > 2 else SAVE_DIR

    if not os.path.exists(img_path):
        print(f"Error: image not found at '{img_path}'")
        sys.exit(1)

    models = load_models(save_dir)
    result = predict(img_path, models)

    print("=" * 55)
    print("  PREDICTION RESULT")
    print("=" * 55)
    print(f"  SVM  →  {result['svm_label']:<22} ({result['svm_confidence']:.1f}% confidence)")
    print(f"  QVC  →  {result['qvc_label']:<22} ({result['qvc_confidence']:.1f}% confidence)")
    print(f"  Classes known: {result['class_names']}")
    if result['svm_label'] == result['qvc_label']:
        print("  ✓  Both models agree.")
    else:
        print("  ⚠  Models disagree.")
    print("=" * 55)