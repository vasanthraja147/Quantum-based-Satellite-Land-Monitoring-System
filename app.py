# ==============================================================================
# app.py  —  Smart Land Monitoring System
# Flask API  |  Hybrid Quantum-Classical ML  |  EuroSAT Satellite Images
#
# Endpoints:
#   GET  /              → serves index.html
#   GET  /health        → health check
#   GET  /classes       → all 10 EuroSAT classes + metadata
#   POST /predict       → SVM + QVC prediction on uploaded image
#   GET  /train_status  → polled by app.js pollTrainingProgress() every 1 s
#   POST /train         → start custom training (background thread)
#   POST /train/stop    → reset training state
#   GET  /user_models   → list all user-trained model sessions (for Custom dropdown)
# ==============================================================================

import os
import time
import threading
import traceback
from flask_cors import CORS
import numpy as np
import sys
from flask import Flask, request, jsonify, send_from_directory
import logging

# ── Fix path for backend modules (add backend/ to PYTHONPATH) ──
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

# ── Local modules ─────────────────────────────────────────────────────────────
from utils     import load_local_eurosat, apply_pca, normalize_data
from model     import HybridQuantumClassifier
from inference import load_models, predict as inference_predict

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Flask init ────────────────────────────────────────────────────────────────
# static_folder="." allows Flask to serve index.html, style.css, app.js
# from the same directory as app.py
app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

# ── Directory paths ───────────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR         = os.path.join(BASE_DIR, "saved_models")
USER_MODELS_DIR  = os.path.join(SAVE_DIR, "user_trained")   # named subfolders per run
DATASET_DIR      = os.path.join(BASE_DIR, "EuroSAT")
UPLOAD_DIR       = os.path.join(BASE_DIR, "_uploads")

for _d in (SAVE_DIR, USER_MODELS_DIR, UPLOAD_DIR):
    os.makedirs(_d, exist_ok=True)

# ── EuroSAT class registry (mirrors EUROSAT_CLASSES in app.js) ────────────────
ALL_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]

CLASS_META = {
    "AnnualCrop":           {"emoji": "🌾", "label": "Annual Crop",           "desc": "Seasonal cropland"},
    "Forest":               {"emoji": "🌲", "label": "Forest",                "desc": "Dense forest / green cover"},
    "HerbaceousVegetation": {"emoji": "🌿", "label": "Herbaceous Vegetation", "desc": "Grassland / shrub areas"},
    "Highway":              {"emoji": "🛣️",  "label": "Highway",               "desc": "Urban road infrastructure"},
    "Industrial":           {"emoji": "🏭", "label": "Industrial",            "desc": "Factories / industrial zones"},
    "Pasture":              {"emoji": "🐄", "label": "Pasture",               "desc": "Grazing land for livestock"},
    "PermanentCrop":        {"emoji": "🍇", "label": "Permanent Crop",        "desc": "Orchards / vineyards"},
    "Residential":          {"emoji": "🏠", "label": "Residential",           "desc": "Housing / settlement areas"},
    "River":                {"emoji": "🌊", "label": "River",                 "desc": "River / stream waterways"},
    "SeaLake":              {"emoji": "💧", "label": "Sea / Lake",            "desc": "Open water bodies"},
}

# ══════════════════════════════════════════════════════════════════════════════
# Model cache  —  loaded once, reused across every /predict request
# ══════════════════════════════════════════════════════════════════════════════

_cached_models = None
_models_lock   = threading.Lock()


def get_models(save_dir=None):
    """
    Return loaded model dict (SVM + PCA + QVC).
    - save_dir=None   -> use pre-trained SAVE_DIR (cached singleton)
    - save_dir=<path> -> load directly from that path (no cache, used for custom models)
    """
    global _cached_models
    if save_dir is not None:
        # Custom user model — load fresh every time (no global cache)
        log.info("Loading custom model from  %s ...", save_dir)
        return load_models(save_dir)
    # Pre-trained path — cached singleton
    if _cached_models is not None:
        return _cached_models
    with _models_lock:
        if _cached_models is None:
            log.info("Loading pre-trained models from  %s ...", SAVE_DIR)
            _cached_models = load_models(SAVE_DIR)
            log.info("Models cached.")
    return _cached_models


def invalidate_model_cache():
    """Call after training so the next /predict loads freshly saved weights."""
    global _cached_models
    with _models_lock:
        _cached_models = None
    log.info("Model cache cleared — will reload on next /predict.")


# ══════════════════════════════════════════════════════════════════════════════
# Training state  —  written by background thread, read by /train_status
# ══════════════════════════════════════════════════════════════════════════════

# Fields match what app.js pollTrainingProgress() reads:
#   data.status   → "training" | "complete" | "error" | "idle"
#   data.epoch    → current epoch number
#   data.loss     → latest average loss
#   data.phase    → human-readable progress label
#   data.results  → final metrics dict (when status == "complete")
_train_state = {
    "status":  "idle",
    "epoch":   0,
    "loss":    0.0,
    "phase":   "",
    "message": "",
    "results": None,
}
_train_lock = threading.Lock()


def _ts(**kw):
    """Update _train_state keys (thread-safe shorthand)."""
    with _train_lock:
        _train_state.update(kw)


# ══════════════════════════════════════════════════════════════════════════════
# Routes — static frontend
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the frontend SPA."""
    return send_from_directory('.', 'frontend/index.html')


@app.route("/health")
def health():
    return jsonify({"status": "ok", "timestamp": time.time()})


@app.route("/classes")
def classes():
    return jsonify({"classes": ALL_CLASSES, "metadata": CLASS_META})


# ══════════════════════════════════════════════════════════════════════════════
# POST /predict
#
# Form-data keys:
#   image  — image file (jpg/png/tif)
#   mode   — "pretrained" | "custom"  (informational; doesn't change code path)
#
# Response JSON (keys must match app.js displayResults()):
#   { success, svm_label, svm_confidence, qvc_label, qvc_confidence, class_names }
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/predict", methods=["POST"])
def predict():
    # ── Validate upload ───────────────────────────────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "Send image as multipart/form-data with key 'image'."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty file."}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        return jsonify({"error": f"Unsupported format '{ext}'. Use JPG / PNG / TIF."}), 400

    # ── Resolve which model directory to use ─────────────────────────────────
    # mode     = "pretrained" | "custom"
    # model_id = folder name inside user_trained/, e.g. "Forest_Highway_binary"
    mode_field = request.form.get("mode", "pretrained")
    model_id   = request.form.get("model_id", "").strip()

    if mode_field == "custom" and model_id:
        model_dir = os.path.join(USER_MODELS_DIR, model_id)
        if not os.path.isdir(model_dir):
            return jsonify({
                "error": f"Custom model '{model_id}' not found. "
                         "Train it first or choose a different model.",
            }), 404
        log.info("Using custom model: %s", model_id)
    else:
        model_dir = None   # None → get_models() uses the pre-trained SAVE_DIR singleton

    # ── Save to temp path (inference.py reads from disk) ─────────────────────
    tmp_path = os.path.join(UPLOAD_DIR, f"tmp_{int(time.time()*1000)}{ext}")
    try:
        file.save(tmp_path)

        # ── Load models ───────────────────────────────────────────────────────
        try:
            models = get_models(save_dir=model_dir)
        except FileNotFoundError as exc:
            return jsonify({
                "error":  "No trained model found. Train a custom model first, or ensure "
                          "pretrained weights exist in saved_models/.",
                "detail": str(exc),
            }), 404

        # ── Run inference ─────────────────────────────────────────────────────
        result = inference_predict(tmp_path, models)

        log.info(
            "Predict -> SVM: %s (%.1f%%)  QVC: %s (%.1f%%)",
            result["svm_label"], result["svm_confidence"],
            result["qvc_label"],  result["qvc_confidence"],
        )

        return jsonify({
            "success":        True,
            "svm_label":      result["svm_label"],
            "svm_confidence": result["svm_confidence"],
            "qvc_label":      result["qvc_label"],
            "qvc_confidence": result["qvc_confidence"],
            "class_names":    result["class_names"],
            "model_id":       model_id or "pretrained",
        })

    except Exception as exc:
        log.error(traceback.format_exc())
        return jsonify({"error": "Prediction failed.", "detail": str(exc)}), 500

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ══════════════════════════════════════════════════════════════════════════════
# GET /train_status
#
# Polled by pollTrainingProgress() in app.js every ~1 second.
# Returns the current _train_state dict.
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/train_status")
def train_status():
    with _train_lock:
        return jsonify(dict(_train_state))


# ══════════════════════════════════════════════════════════════════════════════
# POST /train
#
# JSON body (from app.js startTraining()):
#   { classes, mode, n_qubits, n_layers, epochs, images_per_class, learning_rate }
#
# Returns 202 immediately; actual training runs in a daemon thread.
# Progress is streamed via _train_state → /train_status.
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/train", methods=["POST"])
def train():
    # Block concurrent training
    with _train_lock:
        if _train_state["status"] == "training":
            return jsonify({"error": "Training already in progress. Check /train_status."}), 409

    body = request.get_json(silent=True) or {}

    # ── Extract + validate params ─────────────────────────────────────────────
    classes          = body.get("classes", [])
    mode             = body.get("mode", "binary")          # "binary" | "multi"
    n_qubits         = int(body.get("n_qubits", 4))
    n_layers         = int(body.get("n_layers", 2))
    epochs           = int(body.get("epochs", 10))
    images_per_class = int(body.get("images_per_class", 50))
    learning_rate    = float(body.get("learning_rate", 0.01))

    errors = []
    if not classes:
        errors.append("'classes' list is required.")
    else:
        bad = [c for c in classes if c not in ALL_CLASSES]
        if bad:
            errors.append(f"Unknown class(es): {bad}. Valid: {ALL_CLASSES}")

    if mode == "binary" and len(classes) != 2:
        errors.append("Binary mode requires exactly 2 classes.")
    if mode == "multi" and not (3 <= len(classes) <= 4):
        errors.append("Multi-class mode requires 3–4 classes.")
    if mode not in ("binary", "multi"):
        errors.append("'mode' must be 'binary' or 'multi'.")

    if errors:
        return jsonify({"error": " | ".join(errors)}), 400

    binary_mode = (mode == "binary")

    # ── Reset state and start thread ──────────────────────────────────────────
    _ts(status="training", epoch=0, loss=0.0,
        phase="Initialising pipeline…", message="", results=None)

    def _run_training():
        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader
            from sklearn.svm import SVC
            from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
            import joblib

            # ── 1. Load dataset ───────────────────────────────────────────────
            _ts(phase="Loading EuroSAT dataset…")
            X_train, X_test, y_train, y_test, class_names, _ = load_local_eurosat(
                local_dataset_path=DATASET_DIR,
                classes_to_use=classes,
                images_per_class=images_per_class,
            )

            # ── 2. PCA ────────────────────────────────────────────────────────
            _ts(phase="Applying PCA reduction…")
            X_tr_pca, X_te_pca, pca_model, pca_var = apply_pca(
                X_train, X_test, n_components=n_qubits
            )

            # ── 3. SVM ────────────────────────────────────────────────────────
            _ts(phase="Training Classical SVM…")
            svm = SVC(kernel="rbf", gamma="auto", probability=True, random_state=42)
            t0  = time.time()
            svm.fit(X_tr_pca, y_train)
            svm_time  = time.time() - t0
            svm_preds = svm.predict(X_te_pca)
            svm_acc   = float(accuracy_score(y_test, svm_preds))
            svm_f1    = float(f1_score(y_test, svm_preds, average="weighted", zero_division=0))
            svm_cm    = confusion_matrix(y_test, svm_preds).tolist()
            log.info("SVM ✓  acc=%.1f%%  f1=%.3f  time=%.1fs", svm_acc*100, svm_f1, svm_time)

            # ── 4. Quantum ────────────────────────────────────────────────────
            X_tr_n, X_te_n = normalize_data(X_tr_pca, X_te_pca)
            loss_history   = []
            t0             = time.time()

            if binary_mode:
                # ── Binary QVC ────────────────────────────────────────────────
                qvc     = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
                opt     = torch.optim.Adam(qvc.parameters(), lr=learning_rate)
                loss_fn = nn.BCEWithLogitsLoss()

                X_tr_t = torch.tensor(X_tr_n, dtype=torch.float32)
                y_tr_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
                loader = DataLoader(list(zip(X_tr_t, y_tr_t)), batch_size=5, shuffle=True)

                for ep in range(epochs):
                    ep_losses = []
                    _ts(phase=f"Quantum circuit — epoch {ep+1}/{epochs}", epoch=ep+1)

                    for feats, labels in loader:
                        opt.zero_grad()
                        out  = qvc(feats).unsqueeze(1)
                        loss = loss_fn(out, labels)
                        loss.backward()
                        opt.step()
                        ep_losses.append(loss.item())

                    avg = float(np.mean(ep_losses))
                    loss_history.append(avg)
                    _ts(loss=avg)
                    log.info("  epoch %d/%d  loss=%.4f", ep+1, epochs, avg)

                with torch.no_grad():
                    X_te_t    = torch.tensor(X_te_n, dtype=torch.float32)
                    qvc_preds = (qvc(X_te_t) >= 0).float().numpy().flatten()

                saved_qvc = qvc

            else:
                # ── One-vs-Rest multi-class QVC ───────────────────────────────
                qvc_list      = []
                all_histories = []

                for idx, cname in enumerate(class_names):
                    y_bin   = (y_train == idx).astype(int)
                    qvc_i   = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
                    opt_i   = torch.optim.Adam(qvc_i.parameters(), lr=learning_rate)
                    loss_fn = nn.BCEWithLogitsLoss()
                    X_tr_t  = torch.tensor(X_tr_n, dtype=torch.float32)
                    y_tr_t  = torch.tensor(y_bin,  dtype=torch.float32).unsqueeze(1)
                    loader  = DataLoader(list(zip(X_tr_t, y_tr_t)), batch_size=5, shuffle=True)

                    hist_i = []
                    for ep in range(epochs):
                        ep_losses = []
                        global_ep = idx * epochs + ep + 1
                        _ts(
                            phase=f"QVC '{cname}' vs Rest — epoch {ep+1}/{epochs}",
                            epoch=global_ep,
                        )
                        for feats, labels in loader:
                            opt_i.zero_grad()
                            out  = qvc_i(feats).unsqueeze(1)
                            loss = loss_fn(out, labels)
                            loss.backward()
                            opt_i.step()
                            ep_losses.append(loss.item())

                        avg = float(np.mean(ep_losses))
                        hist_i.append(avg)
                        _ts(loss=avg)

                    qvc_list.append(qvc_i)
                    all_histories.append(hist_i)

                # Aggregate OvR scores
                X_te_t = torch.tensor(X_te_n, dtype=torch.float32)
                with torch.no_grad():
                    scores = np.array([m(X_te_t).numpy() for m in qvc_list])
                qvc_preds = np.argmax(scores.T, axis=1)
                loss_history = all_histories
                saved_qvc    = qvc_list

            qvc_time = time.time() - t0
            qvc_acc  = float(accuracy_score(y_test, qvc_preds))
            qvc_f1   = float(f1_score(y_test, qvc_preds, average="weighted", zero_division=0))
            qvc_cm   = confusion_matrix(y_test, qvc_preds).tolist()
            log.info("QVC ✓  acc=%.1f%%  f1=%.3f  time=%.1fs", qvc_acc*100, qvc_f1, qvc_time)

            # ── 5. Save weights into a named user-model subfolder ────────────
            _ts(phase="Saving model weights...")

            # Folder name encodes exactly what was trained, e.g. "Forest_Highway_binary"
            run_name = "_".join(sorted(classes)) + "_" + mode
            run_dir  = os.path.join(USER_MODELS_DIR, run_name)
            os.makedirs(run_dir, exist_ok=True)

            import joblib
            joblib.dump(svm,       os.path.join(run_dir, "svm_model.pkl"))
            joblib.dump(pca_model, os.path.join(run_dir, "pca_model.pkl"))

            if binary_mode:
                import torch
                torch.save(saved_qvc.state_dict(),
                           os.path.join(run_dir, "qvc_model.pth"))
            else:
                import torch
                for i, m in enumerate(saved_qvc):
                    torch.save(m.state_dict(),
                               os.path.join(run_dir, f"qvc_model_class_{i}.pth"))

            # Save metadata (class names, mode, timestamps) for the model browser
            import json, datetime
            meta = {
                "class_names": list(class_names),
                "binary_mode": binary_mode,
                "n_qubits":    n_qubits,
                "n_layers":    n_layers,
                "run_name":    run_name,
                "trained_at":  datetime.datetime.now().isoformat(timespec="seconds"),
            }
            with open(os.path.join(run_dir, "model_meta.json"), "w") as mf:
                json.dump(meta, mf, indent=2)

            log.info("User model saved -> %s", run_dir)
            # Pre-trained singleton cache unaffected; no invalidation needed
            invalidate_model_cache()

            # ── 6. Finalise ───────────────────────────────────────────────────
            results = {
                # Accuracy / F1 / time  (app.js renderResultsTab reads these)
                "svm_acc":      round(svm_acc, 4),
                "qvc_acc":      round(qvc_acc, 4),
                "svm_f1":       round(svm_f1,  4),
                "qvc_f1":       round(qvc_f1,  4),
                "svm_time":     round(svm_time, 2),
                "qvc_time":     round(qvc_time, 2),
                # Confusion matrices (app.js renderConfusionMatrix reads these)
                "svm_cm":       svm_cm,
                "qvc_cm":       qvc_cm,
                # Loss chart (app.js renderLossResultsChart reads this)
                "loss_history": loss_history,
                # Class names (used in CM headers)
                "class_names":  list(class_names),
                # Metadata
                "binary_mode":  binary_mode,
                "n_qubits":     n_qubits,
                "n_layers":     n_layers,
                "epochs":       epochs,
                "pca_variance": round(pca_var, 2),
                "run_name":     run_name,   # folder name, sent to JS for display
            }

            _ts(status="complete", epoch=epochs, phase="Training complete! ✅", results=results)

        except Exception as exc:
            log.error(traceback.format_exc())
            _ts(status="error", phase="Training failed ❌", message=str(exc))

    threading.Thread(target=_run_training, daemon=True).start()

    return jsonify({
        "success": True,
        "message": "Training started. Poll /train_status for live updates.",
        "config": {
            "classes":          classes,
            "mode":             mode,
            "n_qubits":         n_qubits,
            "n_layers":         n_layers,
            "epochs":           epochs,
            "images_per_class": images_per_class,
            "learning_rate":    learning_rate,
        },
    }), 202


# ── POST /train/stop ──────────────────────────────────────────────────────────

@app.route("/train/stop", methods=["POST"])
def train_stop():
    _ts(status="idle", phase="", message="Stopped by user.")
    return jsonify({"success": True, "message": "Training state reset."})


# ── GET /user_models ─────────────────────────────────────────────────────────
# Returns a list of all user-trained model sessions.
# Each entry: { id, class_names, mode, n_qubits, n_layers, trained_at }
# app.js calls this when the user clicks the Custom mode button.

@app.route("/user_models")
def user_models():
    import json
    models_list = []
    if os.path.isdir(USER_MODELS_DIR):
        for entry in sorted(os.scandir(USER_MODELS_DIR), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            meta_path = os.path.join(entry.path, "model_meta.json")
            if not os.path.exists(meta_path):
                continue
            try:
                with open(meta_path) as mf:
                    meta = json.load(mf)
                models_list.append({
                    "id":          entry.name,
                    "class_names": meta.get("class_names", []),
                    "binary_mode": meta.get("binary_mode", True),
                    "n_qubits":    meta.get("n_qubits", 4),
                    "n_layers":    meta.get("n_layers", 2),
                    "run_name":    meta.get("run_name", entry.name),
                    "trained_at":  meta.get("trained_at", ""),
                })
            except Exception:
                pass   # skip malformed entries silently
    return jsonify({"models": models_list})


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found."}), 404

@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify({"error": "Method not allowed."}), 405

@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "Internal server error."}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║  Smart Land Monitoring System  —  Flask API      ║")
    log.info("╠══════════════════════════════════════════════════╣")
    log.info("║  URL      →  http://localhost:5000               ║")
    log.info("║  Dataset  →  %s", DATASET_DIR.ljust(29) + "║")
    log.info("║  Models   →  %s", SAVE_DIR.ljust(29) + "║")
    log.info("╚══════════════════════════════════════════════════╝")
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)