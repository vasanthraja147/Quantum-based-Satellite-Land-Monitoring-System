# ==============================================================================
# train.py - Full Training Pipeline
# Supports BOTH manual (python train.py) and dynamic (called by Flask) modes
# Models saved with class-specific names for multi-model support
# ==============================================================================

import os
import time
import json
import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Local imports
from model import HybridQuantumClassifier
from utils import load_local_eurosat, apply_pca, normalize_data

# ==============================================================================
# MANUAL CONFIGURATION (used when running python train.py directly)
# ==============================================================================

USE_BINARY_MODE     = True               # True = binary, False = One-vs-Rest

if USE_BINARY_MODE:
    CLASSES             = ["Forest", "Highway"]
    IMAGES_PER_CLASS    = 50
    N_QUBITS            = 4
    EPOCHS              = 20
    BATCH_SIZE          = 5
    LEARNING_RATE       = 0.01
    N_LAYERS            = 2
else:
    CLASSES             = ["Forest", "Highway", "Residential"]
    IMAGES_PER_CLASS    = 40
    N_QUBITS            = 4
    EPOCHS              = 15
    BATCH_SIZE          = 5
    LEARNING_RATE       = 0.01
    N_LAYERS            = 2

LOCAL_DATASET_PATH  = "EuroSAT"          # ← change to your local dataset path
SAVE_DIR            = "saved_models"

os.makedirs(SAVE_DIR, exist_ok=True)


# ==============================================================================
# Classical SVM
# ==============================================================================

def train_classical_svm(X_train, X_test, y_train, y_test, class_names):
    print("\n" + "=" * 70)
    print("TRAINING CLASSICAL SVM")
    print("=" * 70)

    start = time.time()
    svm   = SVC(kernel='rbf', gamma='auto', random_state=42, probability=True)
    svm.fit(X_train, y_train)
    elapsed = time.time() - start

    preds = svm.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    f1    = f1_score(y_test, preds, average='weighted')

    print(f"\n📊 SVM  →  Accuracy: {acc*100:.2f}%  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")
    print("\n" + classification_report(
        y_test, preds,
        target_names=class_names,
        labels=list(range(len(class_names)))
    ))
    return svm, acc, preds, elapsed, f1


# ==============================================================================
# Quantum — Binary Mode
# ==============================================================================

def train_quantum_binary(X_train, X_test, y_train, y_test,
                         n_qubits, epochs, batch_size, lr, n_layers):
    print("\n" + "=" * 70)
    print("TRAINING QUANTUM VQC  (BINARY)")
    print("=" * 70)

    X_train_n, X_test_n = normalize_data(X_train, X_test)

    X_tr = torch.tensor(X_train_n, dtype=torch.float32)
    y_tr = torch.tensor(y_train,   dtype=torch.float32).unsqueeze(1)
    X_te = torch.tensor(X_test_n,  dtype=torch.float32)

    model     = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn   = nn.BCEWithLogitsLoss()
    loader    = DataLoader(list(zip(X_tr, y_tr)), batch_size=batch_size, shuffle=True)

    print(f"\n⚙️  Qubits: {n_qubits} | Layers: {n_layers} | Epochs: {epochs}")

    loss_history = []
    start = time.time()

    for epoch in range(epochs):
        epoch_losses = []
        for features, labels in loader:
            optimizer.zero_grad()
            out  = model(features).unsqueeze(1)
            loss = loss_fn(out, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())

        avg = float(np.mean(epoch_losses))
        loss_history.append(avg)
        print(f"   Epoch {epoch+1:03d}/{epochs}  Loss: {avg:.4f}")

    elapsed = time.time() - start

    with torch.no_grad():
        preds = (model(X_te) >= 0).float().numpy().flatten()

    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average='binary')

    print(f"\n📊 QVC  →  Accuracy: {acc*100:.2f}%  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")

    return model, acc, preds, elapsed, loss_history, f1


# ==============================================================================
# Quantum — One-vs-Rest Multi-class Mode
# ==============================================================================

def train_quantum_ovr(X_train, X_test, y_train, y_test, class_names,
                      n_qubits, epochs, batch_size, lr, n_layers):
    print("\n" + "=" * 70)
    print("TRAINING QUANTUM VQC  (ONE-VS-REST)")
    print("=" * 70)

    models, loss_histories = [], []
    start = time.time()

    for idx, name in enumerate(class_names):
        print(f"\n🔹 Classifier {idx+1}/{len(class_names)}: '{name}' vs Rest")

        y_bin  = (y_train == idx).astype(int)
        X_tr_n, X_te_n = normalize_data(X_train, X_test)

        X_tr = torch.tensor(X_tr_n, dtype=torch.float32)
        y_tr = torch.tensor(y_bin,  dtype=torch.float32).unsqueeze(1)

        model     = HybridQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn   = nn.BCEWithLogitsLoss()
        loader    = DataLoader(list(zip(X_tr, y_tr)), batch_size=batch_size, shuffle=True)

        history = []
        for epoch in range(epochs):
            epoch_losses = []
            for features, labels in loader:
                optimizer.zero_grad()
                out  = model(features).unsqueeze(1)
                loss = loss_fn(out, labels)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())

            avg = float(np.mean(epoch_losses))
            history.append(avg)
            if (epoch + 1) % 5 == 0:
                print(f"      Epoch {epoch+1}/{epochs}  Loss: {avg:.4f}")

        models.append(model)
        loss_histories.append(history)

    elapsed = time.time() - start

    # Aggregate OvR scores
    X_te_n = normalize_data(X_train, X_test)[1]
    X_te_t = torch.tensor(X_te_n, dtype=torch.float32)
    scores = []
    with torch.no_grad():
        for m in models:
            scores.append(m(X_te_t).numpy())

    preds = np.argmax(np.array(scores).T, axis=1)
    acc   = accuracy_score(y_test, preds)
    f1    = f1_score(y_test, preds, average='weighted')

    print(f"\n📊 QVC  →  Accuracy: {acc*100:.2f}%  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")
    print("\n" + classification_report(y_test, preds, target_names=class_names))

    return models, acc, preds, elapsed, loss_histories, f1


# ==============================================================================
# Save All Models  — with class-specific names so multiple models can coexist
# ==============================================================================

def save_models(svm_model, pca_model, qvc_model_or_list,
                binary_mode=True, classes=None, n_qubits=4, n_layers=2):
    print("\n" + "=" * 70)
    print("SAVING MODELS")
    print("=" * 70)

    # Build unique model ID from selected classes
    # e.g. ["Forest", "Highway"] → "Forest_Highway"
    model_id = "_".join(classes) if classes else "default"

    # ── SVM & PCA ──────────────────────────────────────────────────────────────
    svm_path = os.path.join(SAVE_DIR, f"svm_{model_id}.pkl")
    pca_path = os.path.join(SAVE_DIR, f"pca_{model_id}.pkl")
    joblib.dump(svm_model, svm_path)
    joblib.dump(pca_model, pca_path)
    print(f"   ✓ svm_{model_id}.pkl  saved")
    print(f"   ✓ pca_{model_id}.pkl  saved")

    # ── Quantum weights ────────────────────────────────────────────────────────
    if binary_mode:
        qvc_path = os.path.join(SAVE_DIR, f"qvc_{model_id}.pth")
        torch.save(qvc_model_or_list.state_dict(), qvc_path)
        print(f"   ✓ qvc_{model_id}.pth  saved")
    else:
        for i, m in enumerate(qvc_model_or_list):
            qvc_path = os.path.join(SAVE_DIR, f"qvc_{model_id}_class_{i}.pth")
            torch.save(m.state_dict(), qvc_path)
            print(f"   ✓ qvc_{model_id}_class_{i}.pth  saved")

    # ── Metadata JSON (read by /models route + inference.py) ──────────────────
    meta = {
        "model_id":    model_id,
        "classes":     classes or [],
        "binary_mode": binary_mode,
        "n_qubits":    n_qubits,
        "n_layers":    n_layers,
        "trained_at":  time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = os.path.join(SAVE_DIR, f"meta_{model_id}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"   ✓ meta_{model_id}.json  saved")

    print("=" * 70)
    return model_id


# ==============================================================================
# Visualizations
# ==============================================================================

def plot_results(y_test, svm_pred, qvc_pred, class_names,
                 svm_acc, qvc_acc, svm_time, qvc_time, loss_history, model_id="default"):

    # Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, preds, title, cmap in zip(
        axes,
        [svm_pred, qvc_pred],
        ["Classical SVM", "Quantum QVC"],
        ["Blues", "Greens"]
    ):
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(title, fontweight='bold', fontsize=14)
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"confusion_matrices_{model_id}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ confusion_matrices.png")

    # Training loss
    plt.figure(figsize=(10, 6))
    if isinstance(loss_history[0], list):
        for i, h in enumerate(loss_history):
            plt.plot(h, label=f"{class_names[i]}", linewidth=2)
        plt.legend()
        plt.title("Training Loss (One-vs-Rest)", fontweight='bold')
    else:
        plt.plot(loss_history, marker='o', linewidth=2, color='purple')
        plt.title("Quantum Training Loss", fontweight='bold')
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"training_loss_{model_id}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ training_loss.png")

    # Accuracy & time comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    labels = ["Classical SVM", "Quantum QVC"]
    colors = ["#3498db", "#2ecc71"]

    for ax, values, ylabel, fmt in zip(
        axes,
        [[svm_acc*100, qvc_acc*100], [svm_time, qvc_time]],
        ["Accuracy (%)", "Training Time (s)"],
        ["{:.2f}%", "{:.2f}s"]
    ):
        bars = ax.bar(labels, values, color=colors, alpha=0.85, edgecolor='black')
        ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h,
                    fmt.format(h), ha='center', va='bottom', fontweight='bold')

    axes[0].set_title("Accuracy Comparison", fontweight='bold')
    axes[1].set_title("Training Time",        fontweight='bold')
    axes[0].set_ylim([0, 100])
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"model_comparison_{model_id}.png"),
                dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ model_comparison.png")


# ==============================================================================
# Main Pipeline
# ── Called directly:  python train.py           → uses constants above
# ── Called by Flask:  main(classes=[...], ...)  → uses passed parameters
# ==============================================================================

def main(
    classes=None,
    dataset_path=None,
    mode=None,
    n_qubits=None,
    n_layers=None,
    epochs=None,
    batch_size=None,
    images_per_class=None,
    learning_rate=None,
):
    # ── Resolve: use passed params if given, else fall back to constants ───────
    _classes          = classes          if classes          is not None else CLASSES
    _dataset_path     = dataset_path     if dataset_path     is not None else LOCAL_DATASET_PATH
    _binary_mode      = (mode == 'binary') if mode is not None else USE_BINARY_MODE
    _n_qubits         = n_qubits         if n_qubits         is not None else N_QUBITS
    _n_layers         = n_layers         if n_layers         is not None else N_LAYERS
    _epochs           = epochs           if epochs           is not None else EPOCHS
    _batch_size       = batch_size       if batch_size       is not None else BATCH_SIZE
    _images_per_class = images_per_class if images_per_class is not None else IMAGES_PER_CLASS
    _learning_rate    = learning_rate    if learning_rate    is not None else LEARNING_RATE

    print("\n╔" + "=" * 68 + "╗")
    print("║" + "QUANTUM vs CLASSICAL  —  SATELLITE IMAGE CLASSIFIER".center(68) + "║")
    print("║" + f"Mode: {'BINARY' if _binary_mode else 'MULTI-CLASS (OVR)'}".center(68) + "║")
    print("║" + f"Classes: {', '.join(_classes)}".center(68) + "║")
    print("╚" + "=" * 68 + "╝\n")

    # 1. Load data
    X_train, X_test, y_train, y_test, class_names, _ = load_local_eurosat(
        local_dataset_path=_dataset_path,
        classes_to_use=_classes,
        images_per_class=_images_per_class
    )

    # 2. PCA
    X_train_pca, X_test_pca, pca_model, pca_var = apply_pca(
        X_train, X_test, n_components=_n_qubits
    )

    # 3. Train SVM
    svm_model, svm_acc, svm_pred, svm_time, svm_f1 = train_classical_svm(
        X_train_pca, X_test_pca, y_train, y_test, class_names
    )

    # 4. Train Quantum
    if _binary_mode:
        qvc_model, qvc_acc, qvc_pred, qvc_time, loss_history, qvc_f1 = train_quantum_binary(
            X_train_pca, X_test_pca, y_train, y_test,
            _n_qubits, _epochs, _batch_size, _learning_rate, _n_layers
        )
    else:
        qvc_model, qvc_acc, qvc_pred, qvc_time, loss_history, qvc_f1 = train_quantum_ovr(
            X_train_pca, X_test_pca, y_train, y_test, class_names,
            _n_qubits, _epochs, _batch_size, _learning_rate, _n_layers
        )

    # 5. Save models with class-specific name
    model_id = save_models(
        svm_model, pca_model, qvc_model,
        binary_mode=_binary_mode,
        classes=_classes,
        n_qubits=_n_qubits,
        n_layers=_n_layers
    )

    # 6. Visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    plot_results(
        y_test, svm_pred, qvc_pred, class_names,
        svm_acc, qvc_acc, svm_time, qvc_time, loss_history,
        model_id=model_id
    )

    # 7. Results table
    df = pd.DataFrame({
        'Metric':        ['Accuracy (%)', 'F1-Score', 'Training Time (s)'],
        'Classical SVM': [f'{svm_acc*100:.2f}', f'{svm_f1:.4f}', f'{svm_time:.2f}'],
        'Quantum QVC':   [f'{qvc_acc*100:.2f}', f'{qvc_f1:.4f}', f'{qvc_time:.2f}']
    })
    df.to_csv(os.path.join(SAVE_DIR, f"results_{model_id}.csv"), index=False)

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print("\n" + df.to_string(index=False))
    print(f"\n✓ All models and results saved to: {SAVE_DIR}/")
    print(f"✓ Model ID: {model_id}")

    # Return results dict so Flask can use it
    return {
        "model_id":      model_id,
        "classes":       list(class_names),
        "binary_mode":   _binary_mode,
        "svm_acc":       round(float(svm_acc), 4),
        "qvc_acc":       round(float(qvc_acc), 4),
        "svm_f1":        round(float(svm_f1),  4),
        "qvc_f1":        round(float(qvc_f1),  4),
        "svm_time":      round(float(svm_time), 2),
        "qvc_time":      round(float(qvc_time), 2),
        "svm_cm":        confusion_matrix(y_test, svm_pred).tolist(),
        "qvc_cm":        confusion_matrix(y_test, qvc_pred).tolist(),
        "loss_history":  loss_history,
        "pca_variance":  round(float(pca_var), 2),
        "n_qubits":      _n_qubits,
        "n_layers":      _n_layers,
        "epochs":        _epochs,
    }


if __name__ == "__main__":
    main()